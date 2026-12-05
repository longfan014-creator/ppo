#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

V8 PPO 智能体入口。

V8 相对队友版的增量:
- learner 进程线程数从 1 放开到 4 (按 agent_type 判定; actor 仍保 1)
- GPU 上启用 cuDNN benchmark + TF32 + fused Adam
- learner 上 model 用 torch.compile 包装 (失败回退 eager, 平台版本未知)
- init_config 改为根据敌方英雄静态查表动态选召唤师技能
"""

import os

import numpy as np
import torch
from kaiwudrl.interface.agent import BaseAgent
from torch.optim.lr_scheduler import LambdaLR

from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.conf.conf import Config
from agent_ppo.feature.definition import ActData, ObsData
from agent_ppo.model.model import Model

# 全局默认 1 线程兜底, 兼顾 actor 进程不抢 CPU;
# learner 在 Agent.__init__ 中按 agent_type 检测后会放开到 LEARNER_NUM_THREADS。
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    # set_num_interop_threads 必须在创建第一个线程池前调用; 框架已创建时会抛, 静默忽略
    pass


# 可选召唤师技能 (数据协议)
SUMMONER_SKILL_MAP = {
    80102: "治疗",
    80109: "疾跑",
    80104: "惩击",
    80108: "终结",
    80110: "狂暴",
    80105: "干扰",
    80103: "晕眩",
    80107: "净化",
    80121: "弱化",
    80115: "闪现",
}
SUMMONER_SKILL_IDS = list(SUMMONER_SKILL_MAP.keys())

# V8 动态召唤师技能选择: 根据"我方英雄 → 对方英雄"查表
# 设计思路 (1v1 推塔):
#   - 鲁班(112): 远程脆皮, 用闪现/疾跑保持距离 + 拉走位; 对面狄仁杰会有眩晕大招, 选净化解控
#   - 狄仁杰(133): 远程, 但二技能本身有解控, 优先选闪现保走位 / 对鲁班选弱化降伤
# 这个表是"静态查找", 模型不学也用对, 比队友固定闪现稳定提胜率。
HERO_LUBAN = 112
HERO_DIRENJIE = 133
HERO_NAME = {HERO_LUBAN: "鲁班", HERO_DIRENJIE: "狄仁杰"}

SUMMONER_BY_MATCHUP = {
    # (我方, 敌方) -> skill_id
    (HERO_LUBAN, HERO_LUBAN): 80115,        # 鲁班对鲁班: 闪现 (走位拉开互射距离)
    (HERO_LUBAN, HERO_DIRENJIE): 80107,     # 鲁班对狄仁杰: 净化 (解狄仁杰大招眩晕, 反打)
    (HERO_DIRENJIE, HERO_LUBAN): 80115,     # 狄仁杰对鲁班: 闪现 (贴脸放伤害, 鲁班机动差)
    (HERO_DIRENJIE, HERO_DIRENJIE): 80115,  # 狄仁杰对狄仁杰: 闪现 (互拼操作位移)
}
DEFAULT_SUMMONER_SKILL_ID = 80115  # 未知 matchup 时的兜底


class Agent(BaseAgent):
    """KaiwuDRL 调用的 PPO 智能体封装。"""

    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        # cur_model_name 用于避免 Actor 重复加载同一个模型文件。
        # 在分布式训练中，Actor 会周期性从模型池拉取最新模型；
        # 如果文件路径没有变化，直接跳过 load_state_dict 可减少推理进程卡顿。
        self.cur_model_name = ""
        self._last_model_path = None
        self.device = device

        # V8: learner 进程放开线程数; actor 仍保 1 线程不抢 CPU
        is_learner = (
            (isinstance(agent_type, str) and "learner" in agent_type.lower())
            or os.environ.get("IS_LEARNER", "0") == "1"
        )
        if is_learner:
            n_threads = max(1, getattr(Config, "LEARNER_NUM_THREADS", 4))
            torch.set_num_threads(n_threads)

        # V8: learner + GPU 上启用全局加速开关 (actor 推理 batch=1, 收益少不开)
        self._v8_is_learner_on_gpu = (
            is_learner
            and isinstance(self.device, torch.device)
            and self.device.type == "cuda"
        )
        if self._v8_is_learner_on_gpu:
            # cuDNN benchmark: 训练 shape 固定时自动选最快 kernel
            if getattr(Config, "USE_CUDNN_BENCHMARK", True):
                torch.backends.cudnn.benchmark = True
            # TF32: A100/H100 上 matmul/conv 免费提速, 老卡自动忽略
            if getattr(Config, "USE_TF32", True):
                try:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                except AttributeError:
                    pass

        # 创建策略/价值网络，并切换为 channels_last 内存格式
        self.model = Model().to(self.device)
        self.model = self.model.to(memory_format=torch.channels_last)

        # V8: learner + GPU 上用 torch.compile 包装 model (失败回退 eager, 平台版本未知)
        if self._v8_is_learner_on_gpu and getattr(Config, "USE_TORCH_COMPILE", True):
            self.model = self._maybe_compile_model(self.model, logger)

        # ========================== 开发指南对应：维度协议缓存 ==========================
        # 配置维度：这些常量必须和 feature、legal_action、SampleData 的拼接顺序保持一致。
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.lstm_hidden = np.zeros([self.lstm_unit_size])
        self.lstm_cell = np.zeros([self.lstm_unit_size])
        self.label_size_list = Config.LABEL_SIZE_LIST
        self.legal_action_size = Config.LEGAL_ACTION_SIZE_LIST

        # Stage 1 entity-based feature pipeline; instantiated in reset().
        self.feature_processes = None

        # 环境侧状态, 在 reset 时由 observation 填充
        self.hero_camp = 0
        self.player_id = 0
        self.env_id = None

        # ========================== 开发指南对应：算法开发入口 ==========================
        self.train_step = 0
        self.lr = Config.INIT_LEARNING_RATE_START
        parameters = self.model.parameters()
        # V8: GPU 上 fused Adam (PyTorch >=1.13), CPU / 老版本自动回退
        use_fused = (
            getattr(Config, "USE_FUSED_OPTIMIZER", True)
            and isinstance(self.device, torch.device)
            and self.device.type == "cuda"
        )
        adam_kwargs = dict(lr=self.lr, betas=(0.9, 0.999), eps=1e-8)
        if use_fused:
            try:
                self.optimizer = torch.optim.Adam(params=parameters, fused=True, **adam_kwargs)
            except TypeError:
                self.optimizer = torch.optim.Adam(params=parameters, **adam_kwargs)
        else:
            self.optimizer = torch.optim.Adam(params=parameters, **adam_kwargs)
        self.parameters = [p for param_group in self.optimizer.param_groups for p in param_group["params"]]
        self.target_lr = Config.TARGET_LR
        self.target_step = Config.TARGET_STEP
        self.scheduler = LambdaLR(self.optimizer, lr_lambda=self.lr_lambda)

        # 工具对象: reward_manager 在 reset 后按 player_id 初始化
        self.reward_manager = None
        self.logger = logger
        self.monitor = monitor
        self.algorithm = Algorithm(self.model, self.optimizer, self.scheduler, self.device, self.logger, self.monitor)

        super().__init__(agent_type, device, logger, monitor)

    # ------------------------------------------------------------------ #
    # V8 内部辅助: torch.compile 包装 (失败自动回退 eager)                 #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _maybe_compile_model(model, logger=None):
        """尝试用 torch.compile 包装 model; 失败则回退到 eager, 不影响功能。

        失败/回退场景:
          - PyTorch < 2.0: 没有 torch.compile (AttributeError)
          - 平台 triton/cudagraph 不可用 (运行期 RuntimeError)
          - 模型含 compile 不友好的 op (跑通但收益不明显)

        mode="reduce-overhead" 减少 kernel 启动开销, 对 PPO mini-batch 训练特别友好。
        """
        if not hasattr(torch, "compile"):
            if logger:
                logger.info("[V8] torch.compile not available (PyTorch < 2.0), running eager")
            return model
        compile_mode = getattr(Config, "TORCH_COMPILE_MODE", "reduce-overhead")
        try:
            compiled = torch.compile(model, mode=compile_mode)
            if logger:
                logger.info(f"[V8] model compiled with torch.compile(mode={compile_mode!r})")
            return compiled
        except Exception as e:  # noqa: BLE001
            if logger:
                logger.warning(
                    f"[V8] torch.compile failed ({type(e).__name__}: {e}); falling back to eager"
                )
            return model

    def lr_lambda(self, step):
        """线性衰减学习率，target_step 后保持为 target_lr。"""
        # LambdaLR 要求返回“当前学习率 / 初始学习率”的比例。
        # step=0 时返回 1.0；step=target_step 时接近 target_lr / self.lr。
        if step > self.target_step:
            return self.target_lr / self.lr
        return 1.0 - ((1.0 - self.target_lr / self.lr) * step / self.target_step)

    def init_config(self, config_data):
        """V8: 根据敌方英雄查表选召唤师技能 (静态规则, 不需要模型学习)。

        workflow 在 env.reset 前先调本接口, 把返回的 {hero_id: skill_id} 注入 usr_conf。

        查表逻辑见 SUMMONER_BY_MATCHUP:
          - 鲁班对鲁班: 闪现 (拉开互射)
          - 鲁班对狄仁杰: 净化 (解狄仁杰大招眩晕)
          - 狄仁杰对鲁班: 闪现 (贴脸压制)
          - 狄仁杰对狄仁杰: 闪现 (操作位移)
        未知 matchup 默认 DEFAULT_SUMMONER_SKILL_ID (闪现)。
        """
        my_heroes = config_data.get("my_heroes", []) or []
        opponent_heroes = config_data.get("opponent_heroes", []) or []
        opp_hero = opponent_heroes[0] if opponent_heroes else None

        out = {}
        for hero_id in my_heroes:
            skill = SUMMONER_BY_MATCHUP.get(
                (hero_id, opp_hero), DEFAULT_SUMMONER_SKILL_ID
            )
            out[hero_id] = skill
            if self.logger:
                my_name = HERO_NAME.get(hero_id, str(hero_id))
                opp_name = HERO_NAME.get(opp_hero, str(opp_hero))
                self.logger.info(
                    f"[V8] init_config matchup {my_name} vs {opp_name} -> "
                    f"summoner_skill={SUMMONER_SKILL_MAP.get(skill, skill)}({skill})"
                )
        return out

    def reset(self, observation):
        """每局开始时重置阵营、玩家 id、LSTM 状态、奖励管理器和特征处理器。"""
        from agent_ppo.feature.feature_process import EntityFeatureProcess
        from agent_ppo.feature.reward_process import GameRewardManager

        self.hero_camp = int(observation["camp"])
        self.player_id = int(observation["player_id"])
        self.lstm_hidden = np.zeros([self.lstm_unit_size], dtype=np.float32)
        self.lstm_cell = np.zeros([self.lstm_unit_size], dtype=np.float32)
        self.reward_manager = GameRewardManager(self.player_id)
        if self.feature_processes is None:
            self.feature_processes = EntityFeatureProcess(
                main_camp=self.hero_camp,
                main_hero_player_id=self.player_id,
            )
        else:
            self.feature_processes.reset(
                main_camp=self.hero_camp,
                main_hero_player_id=self.player_id,
            )

    def _model_inference(self, list_obs_data):
        """Batch 推理 (本项目通常 batch=1)."""
        batch_size = len(list_obs_data)
        inputs = {}
        for name in Config.ENTITY_SLOTS:
            raw_stack = np.stack([od.feature_dict[f"{name}_raw"] for od in list_obs_data], axis=0)
            mask_stack = np.stack([od.feature_dict[f"{name}_mask"] for od in list_obs_data], axis=0)
            inputs[f"{name}_raw"] = torch.from_numpy(raw_stack).float().to(self.device)
            inputs[f"{name}_mask"] = torch.from_numpy(mask_stack).float().to(self.device)
        global_stack = np.stack([od.feature_dict["global_raw"] for od in list_obs_data], axis=0)
        inputs["global_raw"] = torch.from_numpy(global_stack).float().to(self.device)
        lstm_c = np.stack([od.lstm_cell for od in list_obs_data], axis=0).astype(np.float32)
        lstm_h = np.stack([od.lstm_hidden for od in list_obs_data], axis=0).astype(np.float32)
        inputs["lstm_cell_in"] = torch.from_numpy(lstm_c).to(self.device)
        inputs["lstm_hidden_in"] = torch.from_numpy(lstm_h).to(self.device)

        self.model.set_eval_mode()
        with torch.no_grad():
            output_list = self.model.forward(inputs, inference=True)
        np_out = [o.detach().cpu().numpy() for o in output_list]
        logits, value, lstm_cell_out, lstm_hidden_out = np_out

        list_act_data = []
        for i in range(batch_size):
            legal_action = list_obs_data[i].legal_action
            prob, d_prob, action, d_action = self._sample_masked_action(logits[i], legal_action)
            list_act_data.append(
                ActData(
                    action=action,
                    d_action=d_action,
                    prob=prob,
                    d_prob=d_prob,
                    value=value[i],
                    lstm_cell=lstm_cell_out[i],
                    lstm_hidden=lstm_hidden_out[i],
                )
            )
        return list_act_data

    def predict(self, observation):
        """训练时调用：按概率随机采样动作，保留探索性。"""
        # ========================== 开发指南对应：predict 接口 ==========================
        # 训练时使用 predict，而不是 exploit。
        # predict 会从策略概率分布中采样动作，从而产生探索数据；
        # 这些动作、动作概率和值函数会被 build_frame 记录进训练样本。
        #
        # 这里必须调用 update_status，因为 FrameCollector 依赖 agent.obs_data/act_data
        # 构造当前帧样本。如果忘记更新，样本会使用上一帧甚至空数据。
        obs_data = self.observation_process(observation)
        act_data = self._model_inference([obs_data])[0]
        self.update_status(obs_data, act_data)
        return self.action_process(observation, act_data, True)

    def exploit(self, observation):
        """评估时调用：选择概率最大的动作，减少随机性。"""
        # ========================== 开发指南对应：exploit 接口 ==========================
        # 评估/考试模式通常只调用 reset 和 exploit。
        # exploit 不应该依赖训练样本池、optimizer 或随机探索；
        # 它应尽量输出确定性动作，便于稳定评估模型能力。
        obs_data = self.observation_process(observation)
        act_data = self._model_inference([obs_data])[0]
        self.update_status(obs_data, act_data)
        return self.action_process(observation, act_data, False)

    def observation_process(self, observation):
        """Build new dict-style ObsData (entity feature_dict)."""
        feature_dict = self.feature_processes.process(observation["frame_state"])
        from agent_ppo.debug.stage1_debug import log_feature_dict_stats

        log_feature_dict_stats(
            feature_dict,
            self.logger,
            0,
            observation["frame_state"].get("frame_no", 0),
        )
        return ObsData(
            feature_dict=feature_dict,
            legal_action=np.asarray(observation["legal_action"], dtype=np.float32),
            lstm_cell=self.lstm_cell,
            lstm_hidden=self.lstm_hidden,
        )

    def action_process(self, observation, act_data, is_stochastic):
        """从 ActData 中取出真正下发给环境的动作。"""
        # ========================== 开发指南对应：动作处理 ==========================
        # env.step(actions) 需要的是每个阵营一个动作列表，而不是 ActData 对象。
        # 当前 PPO baseline 的动作结构是 6 个离散 id：
        # [主动作, 分支1, 分支2, 分支3, 分支4, 目标]
        #
        # is_stochastic=True:
        # - 训练模式，返回随机采样 action。
        # is_stochastic=False:
        # - 评估模式，返回最大概率 d_action。
        if is_stochastic:
            return act_data.action
        return act_data.d_action

    def learn(self, list_sample_data):
        """learner 侧训练入口，实际损失计算和反向传播由 Algorithm 负责。"""
        # 分布式训练里，workflow 中调用的是 agent.send_sample_data，
        # learner 进程循环调用的才是这个 learn。
        # 保持这里很薄有利于区分平台通信和算法更新逻辑。
        return self.algorithm.learn(list_sample_data)

    def save_model(self, path=None, id="1"):
        """保存模型权重，文件名必须包含 model.ckpt-id 以适配平台模型池。"""
        # ========================== 开发指南对应：模型保存 ==========================
        # 平台约定模型文件名必须包含 model.ckpt-{id}。
        # 如果保存多个文件，也要保证每个文件名能和 load_model 中的路径规则对应。
        #
        # 开发指南还提到平台会限制保存频率和单任务保存次数；
        # workflow 中的 MODEL_SAVE_INTERVAL 用于降低触发频率。
        #
        # 如果模型在 GPU 上，保存前转 CPU 可以降低跨设备加载问题。
        # 当前 baseline 直接保存 state_dict；如遇到设备兼容问题，可改为：
        # {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        torch.save(self.model.state_dict(), model_file_path)
        self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, path=None, id="1"):
        """加载指定 id 的模型权重；若已是当前模型则跳过重复加载。"""
        # ========================== 开发指南对应：模型加载 ==========================
        # Actor 会按模型同步频率从模型池获取 latest 模型，并通过该接口加载。
        # path 和 id 由框架传入，常见 id 包括 "latest" 或具体训练步数。
        #
        # 注意：
        # - 模型结构变更后，旧 ckpt 可能无法加载。
        # - 对手模型必须与当前代码包模型结构兼容。
        # - map_location=self.device 可避免 CPU/GPU 设备不一致导致加载失败。
        if path is not None:
            self._last_model_path = path
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        if self.cur_model_name == model_file_path:
            self.logger.info(f"current model is {model_file_path}, so skip load model")
            return

        self.model.load_state_dict(torch.load(model_file_path, map_location=self.device))
        self.cur_model_name = model_file_path
        self.logger.info(f"load model {model_file_path} successfully")

    def load_opponent_agent(self, id="1"):
        """框架提供对手模型加载能力，此处按接口保留空实现。"""
        pass

    def update_status(self, obs_data, act_data):
        """缓存当前帧的 observation/action，并推进 LSTM 状态到下一帧。"""
        # build_frame 会读取 self.obs_data 和 self.act_data。
        # LSTM 状态也在这里更新，下一次 observation_process 会把新状态传回模型。
        # 当前 Model 没有真正更新 LSTM 输出，所以这里相当于保持状态透传。
        self.obs_data = obs_data
        self.act_data = act_data
        self.lstm_cell = act_data.lstm_cell
        self.lstm_hidden = act_data.lstm_hidden

    def _sample_masked_action(self, logits, legal_action):
        """
        根据网络 logits 和合法动作掩码采样动作。

        动作空间由多个 label 组成，最后一个 label 是目标选择，它依赖第一个 label
        的主动作，因此需要先采样主动作，再按主动作筛选目标合法性。
        """
        # ========================== 开发指南对应：合法动作协议 ==========================
        # 数据协议中 legal_action 是按动作分支拼接的一维列表。
        # 对前 5 个分支，维度分别等于 LABEL_SIZE_LIST[:5]。
        # 对最后一个目标分支，环境给的是 [主动作数, 目标数] 展平后的 12*9 维。
        #
        # 采样分两套结果：
        # - action/prob: 随机采样动作及其概率，训练 predict 使用。
        # - d_action/d_prob: 最大概率动作及其概率，评估 exploit 和可视化使用。
        #
        # 记录 prob 的原因：PPO 训练需要 pi_old(a|s)，不能只保存 action。
        prob_list = []
        d_prob_list = []
        action_list = []
        d_action_list = []

        label_split_size = [sum(self.label_size_list[: index + 1]) for index in range(len(self.label_size_list))]
        legal_actions = np.split(legal_action, label_split_size[:-1])
        logits_split = np.split(logits, label_split_size[:-1])

        # 先处理除目标 label 外的动作分支。
        # 每个分支先按 legal_action 做 masked softmax，再分别得到随机动作和确定性动作。
        for index in range(0, len(self.label_size_list) - 1):
            probs = self._legal_soft_max(logits_split[index], legal_actions[index])
            prob_list += list(probs)
            d_prob_list += list(probs)
            sample_action = self._legal_sample(probs, use_max=False)
            action_list.append(sample_action)
            d_action = self._legal_sample(probs, use_max=True)
            d_action_list.append(d_action)

        # 最后处理目标选择分支：目标合法性与主动作 action_list[0] 绑定。
        # 例如某个主动作不需要目标，或只能攻击特定目标，环境会在 target_legal_action_o
        # 中给出对应主动作下的目标合法性。
        index = len(self.label_size_list) - 1
        target_legal_action_o = np.reshape(
            legal_actions[index],
            [
                self.legal_action_size[0],
                self.legal_action_size[-1] // self.legal_action_size[0],
            ],
        )
        one_hot_actions = np.eye(self.label_size_list[0])[action_list[0]]
        one_hot_actions = np.reshape(one_hot_actions, [self.label_size_list[0], 1])
        target_legal_action = np.sum(target_legal_action_o * one_hot_actions, axis=0)

        legal_actions[index] = target_legal_action
        probs = self._legal_soft_max(logits_split[-1], target_legal_action)
        prob_list += list(probs)
        sample_action = self._legal_sample(probs, use_max=False)
        action_list.append(sample_action)

        # 确定性动作也要独立计算目标合法性，否则主动作不同会导致目标集合不同。
        # 不能直接复用随机动作 action_list[0] 的 target_legal_action。
        one_hot_actions = np.eye(self.label_size_list[0])[d_action_list[0]]
        one_hot_actions = np.reshape(one_hot_actions, [self.label_size_list[0], 1])
        target_legal_action_d = np.sum(target_legal_action_o * one_hot_actions, axis=0)

        probs = self._legal_soft_max(logits_split[-1], target_legal_action_d)
        d_prob_list += list(probs)
        d_action = self._legal_sample(probs, use_max=True)
        d_action_list.append(d_action)

        return [prob_list], [d_prob_list], action_list, d_action_list

    def _legal_soft_max(self, input_hidden, legal_action):
        """只在合法动作上做 softmax，非法动作概率被压到 0。"""
        _lsm_const_w, _lsm_const_e = 1e20, 1e-5

        # 非法动作会减去一个极大值，使其在 exp 后几乎为 0。
        # 额外加 _lsm_const_e 是为了避免所有合法 logits 极小时出现 0 概率或除零风险。
        # legal_action 必须至少有一个 1；如果全 0，说明环境动作协议或 mask 处理出错。
        tmp = input_hidden - _lsm_const_w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_lsm_const_w, 1)
        tmp = (np.exp(tmp) + _lsm_const_e) * legal_action
        probs = tmp / np.sum(tmp, keepdims=True)
        # float64 避免后续 multinomial/choice 校验时 sum(p) 略大于 1
        return np.asarray(probs, dtype=np.float64)

    def _legal_sample(self, probs, legal_action=None, use_max=False):
        """从一维概率数组中采样；use_max=True 时返回最大概率动作。"""
        probs = np.asarray(probs, dtype=np.float64)
        probs = np.maximum(probs, 0.0)
        total = probs.sum()
        if total <= 0 or not np.isfinite(total):
            return int(np.argmax(probs))
        probs = probs / total

        if use_max:
            return int(np.argmax(probs))

        # np.random.multinomial 对长度 k 的 pvals 只用前 k-1 项，最后一项视为
        # 1-sum(p[:-1])。当末位合法动作概率为 0 时，前 k-1 项之和≈1，浮点误差会
        # 触发 sum(pvals[:-1]) > 1.0。改用 choice 在完整分布上采样更稳。
        legal_idx = np.flatnonzero(probs > 1e-12)
        if legal_idx.size == 0:
            return int(np.argmax(probs))
        if legal_idx.size == 1:
            return int(legal_idx[0])
        sub_p = probs[legal_idx]
        sub_p = sub_p / sub_p.sum()
        return int(np.random.choice(legal_idx, p=sub_p))

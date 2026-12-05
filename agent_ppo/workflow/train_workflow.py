#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

PPO 训练 workflow。

workflow 负责对局循环、阵容配置、模型加载策略、动作预测、样本收集、局末样本发送
以及定时保存模型；真正的模型前向和训练更新分别在 Agent 和 Algorithm 中完成。

开发指南对应关系：
- 《工作流开发》要求 workflow 负责 env.reset/env.step、agent.predict/exploit、
  reward 计算、样本收集、sample_process、agent.learn/send_sample_data 和模型保存。
- 分布式训练中，workflow 侧不直接做 optimizer.step，而是把样本发送给 learner。
- 评估局不采样，只上报评估 reward；训练局才构造 FrameCollector 样本。
"""

import os
import time

import numpy as np

from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery
from tools.env_conf_manager import EnvConfManager
from tools.metrics_utils import get_training_metrics
from tools.model_pool_utils import get_valid_model_pool

from agent_ppo.conf.conf import Config, GameConfig
from agent_ppo.workflow.model_pool_helper import pick_lagged_model_id
from agent_ppo.feature.definition import (
    NONE_ACTION,
    FrameCollector,
    build_frame,
    lineup_iterator_roundrobin_camp_heroes,
    sample_process,
)


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    """平台调用的训练入口。"""
    # ========================== 开发指南对应：workflow 参数 ==========================
    # envs: 平台传入的环境列表，本任务通常只有 envs[0]。
    # agents: 平台根据 algo_conf_hok1v1.toml 实例化的智能体列表，1v1 中为两个。
    # logger: 平台日志对象。
    # monitor: 平台监控对象，可上报 reward/loss/episode_cnt 等指标。
    #
    # 这里不要直接 import 或创建环境，环境由框架管理。
    # do_learns 控制哪些 agent 的样本会发送给 learner。
    do_learns = [True, True]
    last_save_model_time = time.time()

    # 读取训练环境配置，如对手类型、评估间隔、监控阵营和默认阵容。
    # train_env_conf.toml 中字段含义见《数据协议》：
    # monitor_side、auto_switch_monitor_side、opponent_agent、eval_interval、
    # eval_opponent_type、lineups.blue_camp/red_camp。
    env_conf_manager = EnvConfManager(
        config_path="agent_ppo/conf/train_env_conf.toml",
        logger=logger,
    )

    # 阵容迭代器：112 为鲁班七号，133 为狄仁杰。
    # 当前训练会循环双方英雄组合，避免只在单一 matchup 上过拟合。
    lineup_iterator = lineup_iterator_roundrobin_camp_heroes([112, 133])

    episode_runner = EpisodeRunner(
        env=envs[0],
        agents=agents,
        logger=logger,
        monitor=monitor,
        env_conf_manager=env_conf_manager,
        lineup_iterator=lineup_iterator,
    )

    while True:
        # run_episodes 每完成一局就 yield 一批样本。
        # g_data 是长度为 agent_num 的列表，g_data[i] 是第 i 个 agent 的 SampleData 列表。
        for g_data in episode_runner.run_episodes():
            for index, (d_learn, agent) in enumerate(zip(do_learns, agents)):
                if d_learn and len(g_data[index]) > 0:
                    # 这里的 send_sample_data 实际作用是把样本发送到样本池。
                    # 在分布式训练中，真正的 Algorithm.learn 在 learner 进程循环执行。
                    # 如果切换为单机训练模式，才可能直接调用 agent.learn(g_data[index])。
                    agent.send_sample_data(g_data[index])
            g_data.clear()

            now = time.time()
            # 开发指南提到平台有模型保存频率限制；这里按时间间隔保存，避免过于频繁。
            if now - last_save_model_time > GameConfig.MODEL_SAVE_INTERVAL:
                monitor_side = env_conf_manager.get_monitor_side()
                agents[monitor_side].save_model()
                last_save_model_time = now


class EpisodeRunner:
    """封装单环境的连续对局循环。"""

    # monitor_builder 中 metrics_name → 上报字段名（局内累计）
    _MONITOR_METRIC_TO_FIELD = {
        "rw_tower": "tower_hp_point",
        "rw_kill": "kill_death",
        "rw_hurt_hero": "hurt_to_hero",
        "rw_overextend": "overextend",
        "rw_attack_twr": "attack_tower",
        "rw_defend_twr": "defend_tower",
        "ev_cake": "cake_partial",
        "ev_regen": "regen_skill",
        "ev_recall": "recall_success",
    }

    def __init__(self, env, agents, logger, monitor, env_conf_manager, lineup_iterator):
        self.env = env
        self.agents = agents
        self.logger = logger
        self.monitor = monitor
        self.env_conf_manager = env_conf_manager
        self.lineup_iterator = lineup_iterator
        self.agent_num = len(agents)
        self.episode_cnt = 0
        self.last_report_monitor_time = 0
        self._z_samples = []
        self._wall_proximity_count = 0
        self._total_frame_count = 0
        self._reward_breakdown = {}
        self._reward_breakdown_weighted = {}

    def _call_init_config(self, usr_conf):
        """调用双方 agent.init_config 选择召唤师技能，并写回 usr_conf。"""
        # ========================== 开发指南对应：召唤师技能选择流程 ==========================
        # 指南中的流程是：
        # 1. 根据阵容构造 usr_conf。
        # 2. env.reset 之前调用 agent.init_config(lineups/config_data)。
        # 3. 把技能选择结果写回 usr_conf。
        # 4. env.reset(usr_conf) 启动对局。
        #
        # 这样召唤师技能会在对局初始化阶段生效，而不是对局开始后再改变。
        blue_hero_ids, red_hero_ids = EnvConfManager.extract_hero_ids_from_usr_conf(usr_conf)

        # agent[0] 控制蓝方，agent[1] 控制红方。
        camp_keys = ["blue_camp", "red_camp"]

        for agent_idx, agent in enumerate(self.agents):
            if agent_idx == 0:
                my_hero_ids = blue_hero_ids
                opponent_hero_ids = red_hero_ids
                camp_key = camp_keys[0]
            else:
                my_hero_ids = red_hero_ids
                opponent_hero_ids = blue_hero_ids
                camp_key = camp_keys[1]

            config_data = {
                "my_camp": camp_key,
                "my_heroes": my_hero_ids,
                "opponent_heroes": opponent_hero_ids,
            }

            select_skills = agent.init_config(config_data)
            EnvConfManager.inject_select_skills(usr_conf, camp_key, select_skills)
            self.logger.info(f"Agent[{agent_idx}] init_config: camp={camp_key}, select_skills={select_skills}")

    def _reset_reward_breakdown(self):
        self._reward_breakdown = {k: 0.0 for k in GameConfig.MONITOR_REWARD_KEYS}
        self._reward_breakdown_weighted = {k: 0.0 for k in GameConfig.MONITOR_REWARD_KEYS}

    def _track_reward_breakdown(self, reward_dict):
        if not reward_dict:
            return
        for key in GameConfig.MONITOR_REWARD_KEYS:
            val = float(reward_dict.get(key, 0.0))
            self._reward_breakdown[key] += val
            weight = GameConfig.REWARD_WEIGHT_DICT.get(key, 0.0)
            self._reward_breakdown_weighted[key] += val * weight

    def _reward_breakdown_monitor_payload(self):
        """局末监控字段：rw_* 为加权贡献，ev_* 为稀疏事件 raw 累计次数。"""
        payload = {}
        for metric, key in self._MONITOR_METRIC_TO_FIELD.items():
            if metric.startswith("ev_"):
                payload[metric] = round(self._reward_breakdown.get(key, 0.0), 4)
            else:
                payload[metric] = round(self._reward_breakdown_weighted.get(key, 0.0), 4)
        return payload

    def run_episodes(self):
        """持续运行对局；每局结束后产出可训练样本。"""
        # 这个生成器每局结束 yield 一次样本。
        # workflow 外层收到样本后负责发送给 learner。
        while True:
            # 读取平台训练指标并写入日志，便于排查环境吞吐或异常。
            training_metrics = get_training_metrics()
            if training_metrics:
                for key, value in training_metrics.items():
                    if key == "env":
                        for env_key, env_value in value.items():
                            self.logger.info(f"training_metrics {key} {env_key} is {env_value}")
                    else:
                        self.logger.info(f"training_metrics {key} is {value}")

            # 更新对局配置；lineup 是当前局双方英雄 id。
            # update_config 会根据 eval_interval 决定当前局是否为评估局 is_eval。
            # monitor_side 表示当前监控视角，训练中评估 reward 会按该阵营上报。
            lineup = next(self.lineup_iterator)
            usr_conf, is_eval, monitor_side = self.env_conf_manager.update_config(lineup)
            self.logger.info(
                f"episode={self.episode_cnt} lineup blue={lineup[0]} red={lineup[1]} "
                f"is_eval={is_eval} monitor_side={monitor_side}"
            )

            # 让 agent 根据阵容选择召唤师技能。
            self._call_init_config(usr_conf)

            # 启动新对局，env.reset 返回初始 observation。
            # env_obs 顶层结构见《数据协议》：
            # frame_no、observation、extra_info、terminated、truncated。
            # observation 内部按 "0"/"1" 保存双方局部观测。
            env_obs = self.env.reset(usr_conf=usr_conf)
            if handle_disaster_recovery(env_obs, self.logger):
                break

            observation = env_obs["observation"]
            extra_info = env_obs["extra_info"]

            # reset_agents 会加载模型、设置采样开关，然后调用 agent.reset。
            # 必须在进入 while 帧循环之前完成，否则 agent 没有 reward_manager/feature_processes。
            self.reset_agents(observation)
            self._z_samples = []
            self._wall_proximity_count = 0
            self._total_frame_count = 0
            self._reset_reward_breakdown()
            frame_collector = FrameCollector(self.agent_num)

            self.episode_cnt += 1
            frame_no = 0
            reward_sum_list = [0] * self.agent_num
            is_train_test = os.environ.get("is_train_test", "False").lower() == "true"
            self.logger.info(f"Episode {self.episode_cnt} start, usr_conf is {usr_conf}")

            # 初始帧也需要计算 reward，后续 build_frame 会从 observation 中读取。
            # 由于 save_frame 会把当前帧 reward 回填给上一帧，初始帧 reward 通常只用于
            # 保证 observation 结构完整。
            for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                if do_sample:
                    reward = agent.reward_manager.result(observation[str(i)]["frame_state"])
                    observation[str(i)]["reward"] = reward
                    reward_sum_list[i] += reward["reward_sum"]
                    if i == monitor_side:
                        self._track_reward_breakdown(reward)

            while True:
                # 若某个 agent 不预测，环境会使用默认 NONE_ACTION。
                # common_ai 对手由环境内部规则控制，因此该侧不需要 agent 输出真实动作。
                actions = [NONE_ACTION] * self.agent_num

                for index, (do_predict, do_sample, agent) in enumerate(
                    zip(self.do_predicts, self.do_samples, self.agents)
                ):
                    if do_predict:
                        # 训练局用 predict：带随机采样，保留探索，并记录 prob/value。
                        # 评估局用 exploit：取最大概率动作，输出更稳定。
                        if not is_eval:
                            actions[index] = agent.predict(observation[str(index)])
                        else:
                            actions[index] = agent.exploit(observation[str(index)])

                        # 评估局不采样；非训练侧或 common_ai 对手也不采样。
                        # build_frame 必须紧跟 predict/exploit 之后，因为它读取 agent 缓存的
                        # obs_data/act_data。
                        if not is_eval and do_sample:
                            frame = build_frame(agent, observation[str(index)])
                            frame_collector.save_frame(frame, agent_id=index)

                # 推进环境一帧，得到下一帧状态。
                # env.step 的 actions 是长度为 2 的列表，元素是各阵营动作列表。
                env_reward, env_obs = self.env.step(actions)
                if handle_disaster_recovery(env_obs, self.logger):
                    break

                frame_no = env_obs["frame_no"]
                observation = env_obs["observation"]
                extra_info = env_obs["extra_info"]
                terminated = env_obs["terminated"]
                truncated = env_obs["truncated"]

                # 为每个参与采样的 agent 计算当前帧奖励。
                # 注意这里没有直接使用 env_reward；强化学习 reward 由 GameRewardManager
                # 基于 frame_state 自定义计算，便于加入开发者的领域知识。
                for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                    if do_sample:
                        reward = agent.reward_manager.result(observation[str(i)]["frame_state"])
                        observation[str(i)]["reward"] = reward
                        reward_sum_list[i] += reward["reward_sum"]
                        if i == monitor_side:
                            self._track_reward_breakdown(reward)

                if not is_eval:
                    hero = None
                    for h in observation[str(monitor_side)]["frame_state"]["hero_states"]:
                        if h.get("camp") == (1 if monitor_side == 0 else 2):
                            hero = h
                            break
                    if hero is not None:
                        self._z_samples.append(float(hero["location"]["z"]))
                        x = hero["location"]["x"]
                        z = hero["location"]["z"]
                        wall_distances = [
                            max(0, (Config.MAP_HALF - x) / Config.MAP_HALF),
                            max(0, (Config.MAP_HALF + x) / Config.MAP_HALF),
                            max(0, (Config.MAP_HALF - z) / Config.MAP_HALF),
                            max(0, (Config.MAP_HALF + z) / Config.MAP_HALF),
                        ]
                        if min(wall_distances) < 0.1:
                            self._wall_proximity_count += 1
                        self._total_frame_count += 1

                # 正常终止、超时终止，或 train_test 模式下达到 1000 帧都结束本局。
                # 数据协议中 terminated 表示任务正常结束，truncated 表示超时/异常中断。
                # train_test 限制 1000 帧是为了本地快速联调。
                is_gameover = terminated or truncated or (is_train_test and frame_no >= 1000)
                if is_gameover:
                    self.logger.info(
                        f"episode_{self.episode_cnt} terminated in fno_{frame_no}, truncated:{truncated}, eval:{is_eval}, reward_sum:{reward_sum_list[monitor_side]}"
                    )
                    from agent_ppo.debug.stage1_debug import (
                        log_episode_walk_metrics,
                        log_soldier_slot_hint,
                    )

                    log_episode_walk_metrics(
                        self.logger,
                        self.episode_cnt,
                        frame_no,
                        reward_sum_list[monitor_side],
                        truncated,
                        is_eval,
                        self._z_samples,
                        self._wall_proximity_count,
                        self._total_frame_count,
                    )
                    monitor_agent = self.agents[monitor_side]
                    if getattr(monitor_agent, "feature_processes", None) is not None:
                        log_soldier_slot_hint(
                            self.logger,
                            self.episode_cnt,
                            frame_no,
                            monitor_agent.feature_processes.soldier,
                            observation[str(monitor_side)]["frame_state"],
                        )
                    for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                        if not is_eval and do_sample:
                            win_value = observation[str(i)].get("win", 0)
                            if terminated:
                                win_lose_reward = 5.0 if win_value == 1 else -5.0
                            else:
                                win_lose_reward = 0.0
                            current_reward = observation[str(i)]["reward"]["reward_sum"]
                            observation[str(i)]["reward"]["reward_sum"] = current_reward + win_lose_reward
                            reward_sum_list[i] += win_lose_reward
                            frame_collector.save_last_frame(
                                agent_id=i,
                                reward=observation[str(i)]["reward"]["reward_sum"],
                            )

                    now = time.time()
                    if now - self.last_report_monitor_time >= 60:
                        monitor_data = {"episode_cnt": self.episode_cnt}
                        if self.monitor:
                            if is_eval:
                                monitor_data["reward"] = round(reward_sum_list[monitor_side], 2)
                            monitor_data.update(self._reward_breakdown_monitor_payload())
                            if self._z_samples:
                                z_arr = np.array(self._z_samples)
                                offset_arr = np.abs(z_arr)
                                monitor_data["hero_z_mean"] = float(z_arr.mean())
                                monitor_data["hero_z_std"] = float(z_arr.std())
                                monitor_data["lane_offset_p50"] = float(
                                    np.percentile(offset_arr, 50)
                                )
                                monitor_data["lane_offset_p90"] = float(
                                    np.percentile(offset_arr, 90)
                                )
                            if self._total_frame_count > 0:
                                monitor_data["wall_proximity_ratio"] = (
                                    self._wall_proximity_count
                                    / float(self._total_frame_count)
                                )
                            self.monitor.put_data({os.getpid(): monitor_data})
                            self.last_report_monitor_time = now

                    # 局末计算 GAE 并返回训练样本。
                    # FrameCollector.sample_process 会把轨迹转换为 SampleData 列表。
                    # 评估局不生成训练样本，避免评估数据污染训练分布。
                    if len(frame_collector) > 0 and not is_eval:
                        list_agents_samples = sample_process(frame_collector)
                        yield list_agents_samples
                    break

    def reset_agents(self, observation):
        """按训练配置加载模型、设置采样开关，并重置双方 agent。"""
        # ========================== 开发指南对应：训练/评估模型加载策略 ==========================
        # monitor_side 是当前训练/评估关注的一侧：
        # - monitor_side agent 使用 latest 模型，作为训练主模型。
        # - 对手可以是 common_ai、selfplay 或指定模型 id。
        #
        # do_predicts:
        # - False 表示该侧不调用 agent.predict/exploit，使用 NONE_ACTION 或环境规则。
        # do_samples:
        # - False 表示该侧不进入 FrameCollector，不给 learner 发送样本。
        opponent_agent = self.env_conf_manager.get_opponent_agent()
        monitor_side = self.env_conf_manager.get_monitor_side()
        is_train_test = os.environ.get("is_train_test", "False").lower() == "true"

        # do_predicts 控制是否预测动作；do_samples 控制是否把该侧数据放入训练样本。
        self.do_predicts = [True, True]
        self.do_samples = [True, True]

        for i, agent in enumerate(self.agents):
            if i == monitor_side:
                # 训练主视角始终使用最新模型。
                # load_model(id="latest") 的 path 由框架注入，Agent.load_model 只拼文件名。
                agent.load_model(id="latest")
            else:
                if opponent_agent == "common_ai":
                    # 规则 AI 对手不需要加载模型，也不需要本侧预测和采样。
                    self.do_predicts[i] = False
                    self.do_samples[i] = False
                elif opponent_agent == "selfplay":
                    model_dir = getattr(
                        self.agents[monitor_side], "_last_model_path", None
                    ) or getattr(agent, "_last_model_path", None)
                    lag_id = pick_lagged_model_id(
                        model_dir,
                        lag_steps=GameConfig.OPPONENT_LAG_STEPS,
                        min_ckpts=GameConfig.OPPONENT_LAG_MIN_CKPTS,
                    )
                    agent.load_model(id=lag_id)
                    self.logger.info(
                        f"selfplay opponent agent[{i}] load_model id={lag_id} "
                        f"(dir={model_dir})"
                    )
                else:
                    # 使用 kaiwu.json 中配置的指定对手模型。
                    # 数据协议/指南说明：模型 id 需要先写入 kaiwu.json 的 model_pool。
                    eval_candidate_model = get_valid_model_pool(self.logger)
                    if int(opponent_agent) not in eval_candidate_model:
                        raise Exception(f"opponent_agent model_id {opponent_agent} not in {eval_candidate_model}")
                    if is_train_test:
                        self.logger.info("Run train_test, cannot get opponent agent, so replace with latest model")
                        agent.load_model(id="latest")
                    else:
                        agent.load_opponent_agent(id=opponent_agent)
                    self.do_samples[i] = False

            # reset 必须放在模型加载之后，这样 agent 可以带着正确模型状态进入新对局。
            agent.reset(observation[str(i)])

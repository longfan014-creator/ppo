#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

PPO 数据结构和样本整理工具。

这里定义了 ObsData、ActData、SampleData，并负责把对局中的逐帧信息整理为
learner 可消费的定长训练样本。

开发指南对应关系：
- 《特征处理》要求定义 ObsData、ActData、SampleData 三类数据结构。
- observation_process 返回 ObsData，predict/exploit 返回环境动作前会先得到 ActData。
- sample_process 把轨迹 Frame 转成 SampleData，供 agent.learn/learner 训练。
- 分布式训练中 SampleData 需要能被样本池传输，因此本项目用一个一维 sample 数组
  承载所有字段。
"""

import collections
import itertools
import random

import numpy as np
from common_python.utils.common_func import Frame, create_cls

from agent_ppo.conf.conf import Config


def _lineup_iterator_shuffle_cycle(camps):
    """无限循环返回阵容组合，每轮开始前打乱顺序。"""
    while True:
        random.shuffle(camps)
        for camp in camps:
            yield camp


def lineup_iterator_roundrobin_camp_heroes(camp_heroes=None):
    """生成双方英雄阵容的两两组合，并以打乱后的循环顺序返回。"""
    # 开发指南/数据协议中当前可选英雄为 112=鲁班七号、133=狄仁杰。
    # itertools.product(camp_heroes, camp_heroes) 会生成：
    # [112,112], [112,133], [133,112], [133,133]。
    # 外层 shuffle cycle 让训练不要长期固定同一个阵容顺序。
    if not camp_heroes:
        raise Exception("camp_heroes is empty")

    camps = []
    for lineups in itertools.product(camp_heroes, camp_heroes):
        camp = []
        for lineup in lineups:
            camp.append(lineup)
        camps.append(camp)
    return _lineup_iterator_shuffle_cycle(camps)


# Stage 1 entity-dict ObsData. feature_dict 是 EntityFeatureProcess 输出的完整 dict.
ObsData = create_cls(
    "ObsData",
    feature_dict=None,
    legal_action=None,
    lstm_cell=None,
    lstm_hidden=None,
)

# ========================== 开发指南对应：ActData ==========================
# 模型输出数据：action 为采样动作，d_action 为确定性动作；prob/d_prob 用于训练和可视化。
# - action: predict 训练采样用，会写入 Frame.action。
# - d_action: exploit 评估用，通常是最大概率动作。
# - prob: 采样时完整动作概率，PPO 训练时作为旧策略概率 old_prob。
# - value: 采样时的 V(s)，用于局末计算 GAE。
# - lstm_cell/lstm_hidden: 下一个时刻要传回模型的状态。
ActData = create_cls(
    "ActData",
    action=None,
    d_action=None,
    prob=None,
    d_prob=None,
    value=None,
    lstm_cell=None,
    lstm_hidden=None,
)

# ========================== 开发指南对应：SampleData ==========================
# 训练样本总维度由 Config.data_shapes 决定，必须和 Algorithm.learn 的拆分逻辑一致。
# 这里的 sample 是扁平数组，包含 16 帧序列和一份初始 LSTM 状态。
#
# 如果要实现开发指南中提到的 SampleData2NumpyData/NumpyData2SampleData，
# 当前最直接的映射就是：
# - SampleData2NumpyData(g_data) -> g_data.sample
# - NumpyData2SampleData(s_data) -> SampleData(sample=s_data)
# 本代码包依赖平台封装，未显式写这两个函数，但 sample 字段就是为传输准备的。
SampleData = create_cls(
    "SampleData",
    sample=sum([shape[0] for shape in Config.data_shapes]),
)

# 默认空动作：当某个 agent 不预测时，环境会使用它。
NONE_ACTION = [0, 15, 15, 15, 15, 0]


def sample_process(collector):
    """调用 FrameCollector 将缓存帧转为训练样本。"""
    # workflow 在局末调用 sample_process(frame_collector)，返回 list_agents_samples。
    # 之后 agent.send_sample_data 会把每个 agent 的样本发往 learner。
    return collector.sample_process()


def build_frame(agent, observation):
    """Build a single Frame for FrameCollector. Stage 1: entity-dict 协议."""
    obs_data, act_data = agent.obs_data, agent.act_data
    is_train = False
    frame_state = observation["frame_state"]
    hero_list = frame_state["hero_states"]
    frame_no = frame_state["frame_no"]

    for hero in hero_list:
        if int(hero["camp"]) == agent.hero_camp:
            is_train = hero["hp"] > 0

    feature_dict = obs_data.feature_dict
    reward = observation["reward"]["reward_sum"]
    sub_action_mask = observation["sub_action_mask"]
    prob, value, action = act_data.prob, act_data.value, act_data.action
    lstm_cell, lstm_hidden = act_data.lstm_cell, act_data.lstm_hidden
    legal_action = _update_legal_action(observation["legal_action"], action)

    frame = Frame(
        frame_no=frame_no,
        feature_dict=feature_dict,
        legal_action=np.asarray(legal_action, dtype=np.float32).reshape([-1]),
        action=action,
        reward=reward,
        reward_sum=0,
        value=value.flatten()[0],
        next_value=0,
        advantage=0,
        prob=prob,
        sub_action=sub_action_mask[str(action[0])],
        lstm_info=np.concatenate([lstm_cell.flatten(), lstm_hidden.flatten()]).reshape([-1]),
        is_train=False if action[0] < 0 else is_train,
    )
    return frame


def _update_legal_action(original_la, action):
    """把目标分支合法动作从二维 [主动作, 目标] 压缩成当前主动作对应的一维目标掩码。"""
    # 原始 legal_action 排列：
    # [分支0(12), 分支1(16), 分支2(16), 分支3(16), 分支4(16), 目标分支(12*9)]
    # 压缩后排列：
    # [分支0(12), 分支1(16), 分支2(16), 分支3(16), 分支4(16), 当前主动作目标(9)]
    #
    # 这样压缩后总维度为 12+16+16+16+16+9=85，
    # 对应 Config.SERI_VEC_SPLIT_SHAPE[1]。
    target_size = Config.LABEL_SIZE_LIST[-1]
    top_size = Config.LABEL_SIZE_LIST[0]
    original_la = np.array(original_la)
    fix_part = original_la[: -target_size * top_size]
    target_la = original_la[-target_size * top_size :]
    target_la = target_la.reshape([top_size, target_size])[action[0]]
    return np.concatenate([fix_part, target_la], axis=0)


class FrameCollector:
    """按 agent 缓存帧数据，并在局末整理成 learner 样本。"""

    def __init__(self, num_agents):
        # _data_shapes 是展开后字段长度，_LSTM_FRAME 是每条样本包含的帧数。
        # 注意：rl_data_map 使用 OrderedDict，要求 save_frame 按 frame_no 顺序写入。
        self._data_shapes = Config.data_shapes
        self._LSTM_FRAME = Config.LSTM_TIME_STEPS

        self.num_agents = num_agents
        self.rl_data_map = [collections.OrderedDict() for _ in range(num_agents)]
        self.m_replay_buffer = [[] for _ in range(num_agents)]

        self.gamma = Config.GAMMA
        self.lamda = Config.LAMDA

    def reset(self, num_agents):
        """清空每个 agent 的帧缓存和回放样本。"""
        self.num_agents = num_agents
        self.rl_data_map = [collections.OrderedDict() for _ in range(self.num_agents)]
        self.m_replay_buffer = [[] for _ in range(self.num_agents)]

    def save_frame(self, rl_data_info, agent_id):
        """按帧号顺序保存样本，并把当前帧 value 写入上一帧 next_value。"""
        # GAE 需要 r_t、V(s_t)、V(s_{t+1})。
        # 当前帧 rl_data_info.value 实际上是上一帧的 next_value，
        # 所以这里在保存当前帧前，先回填上一帧 last_rl_data_info.next_value。
        #
        # 当前帧的 reward 也回填给上一帧，因为 reward 是 env.step 后才知道的。
        # 这就是为什么 save_frame 会把 rl_data_info.reward 先裁剪，再写入 last frame。
        reward = self._clip_reward(rl_data_info.reward)

        if len(self.rl_data_map[agent_id]) > 0:
            last_key = list(self.rl_data_map[agent_id].keys())[-1]
            last_rl_data_info = self.rl_data_map[agent_id][last_key]
            last_rl_data_info.next_value = rl_data_info.value
            last_rl_data_info.reward = reward

        rl_data_info.reward = 0
        self.rl_data_map[agent_id][rl_data_info.frame_no] = rl_data_info

    def save_last_frame(self, reward, agent_id):
        """对局结束时为最后一帧补齐终止状态的 reward 和 next_value。"""
        # 终止状态没有下一帧价值估计，因此 next_value=0。
        # 最后一帧 reward 由结束帧 observation 中的 reward_sum 提供。
        if len(self.rl_data_map[agent_id]) > 0:
            last_key = list(self.rl_data_map[agent_id].keys())[-1]
            last_rl_data_info = self.rl_data_map[agent_id][last_key]
            last_rl_data_info.next_value = 0
            last_rl_data_info.reward = reward

    def sample_process(self):
        """计算 GAE 并按 LSTM_TIME_STEPS 打包训练样本。"""
        self._calc_reward()
        self._format_data()
        return self.m_replay_buffer

    def _calc_reward(self):
        """
        使用 GAE 计算累计回报和优势函数。

        reward_sum 用于 value loss；advantage 用于 policy loss。
        """
        # GAE 反向遍历轨迹：
        # delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
        # gae_t = delta_t + gamma * lambda * gae_{t+1}
        # reward_sum_t = gae_t + V(s_t)
        #
        # reward_sum 监督 value head，advantage 作为 policy loss 的权重。
        # 如果 reward 设计改动后训练非常不稳，优先检查这里得到的 advantage 量级。
        for i in range(self.num_agents):
            reversed_keys = list(self.rl_data_map[i].keys())
            reversed_keys.reverse()
            gae, last_gae = 0.0, 0.0
            for j in reversed_keys:
                rl_info = self.rl_data_map[i][j]
                delta = -rl_info.value + rl_info.reward + self.gamma * rl_info.next_value
                gae = gae * self.gamma * self.lamda + delta
                rl_info.advantage = gae
                rl_info.reward_sum = gae + rl_info.value

    def _build_single_frame_fields(self, rl_info):
        """按 DATA_SPLIT_SHAPE[:-2] 顺序返回单帧每个字段的 1D ndarray 列表。"""
        fd = rl_info.feature_dict
        parts = []
        for name in Config.ENTITY_SLOTS:
            parts.append(fd[f"{name}_raw"].reshape(-1).astype(np.float32))
            parts.append(fd[f"{name}_mask"].reshape(-1).astype(np.float32))
        parts.append(fd["global_raw"].reshape(-1).astype(np.float32))
        parts.append(rl_info.legal_action.reshape(-1).astype(np.float32))
        seri_vec = np.concatenate(parts, axis=0)
        assert seri_vec.shape[0] == Config.DATA_SPLIT_SHAPE[0]

        fields = [seri_vec]
        fields.append(np.asarray([rl_info.reward_sum], dtype=np.float32))
        fields.append(np.asarray([rl_info.advantage], dtype=np.float32))
        for k in range(6):
            fields.append(np.asarray([rl_info.action[k]], dtype=np.float32))
        prob_flat = np.asarray(rl_info.prob[0], dtype=np.float32)
        idx = 0
        for sz in Config.LABEL_SIZE_LIST:
            fields.append(prob_flat[idx: idx + sz])
            idx += sz
        for k in range(6):
            fields.append(np.asarray([rl_info.sub_action[k]], dtype=np.float32))
        fields.append(np.asarray([1.0 if rl_info.is_train else 0.0], dtype=np.float32))
        fields.append(np.asarray([float(rl_info.value)], dtype=np.float32))
        return fields

    def _build_lstm_chunk_sample(self, frames, lstm_init):
        """16 帧序列按字段拼接：[field0×16 | field1×16 | ... | lstm_cell | lstm_hidden]。

        learner 侧 Config.data_shapes = [v*T for v in DATA_SPLIT_SHAPE[:-2]] + lstm，
        要求同一字段的 16 帧值连续排列，否则 Algorithm.learn split 会错位。
        """
        per_frame_fields = [self._build_single_frame_fields(f) for f in frames]
        n_fields = len(Config.DATA_SPLIT_SHAPE) - 2
        body_parts = []
        for field_idx in range(n_fields):
            body_parts.append(
                np.concatenate(
                    [per_frame_fields[t][field_idx] for t in range(len(frames))],
                    axis=0,
                )
            )
        body = np.concatenate(body_parts, axis=0)
        lstm_cell = lstm_init[: Config.LSTM_UNIT_SIZE].astype(np.float32)
        lstm_hidden = lstm_init[Config.LSTM_UNIT_SIZE:].astype(np.float32)
        full = np.concatenate([body, lstm_cell, lstm_hidden], axis=0)
        assert full.shape[0] == Config.SAMPLE_DIM, (
            f"sample dim {full.shape[0]} != {Config.SAMPLE_DIM}"
        )
        return full

    def _format_data(self):
        """Stage 2: 滑动窗口 LSTM_TIME_STEPS 帧打包为一条样本。"""
        t_steps = Config.LSTM_TIME_STEPS
        zero_lstm = np.zeros(Config.LSTM_UNIT_SIZE * 2, dtype=np.float32)
        for i in range(self.num_agents):
            keys = sorted(self.rl_data_map[i].keys())
            if len(keys) < t_steps:
                continue
            for start in range(len(keys) - t_steps + 1):
                chunk_keys = keys[start: start + t_steps]
                frames = [self.rl_data_map[i][k] for k in chunk_keys]
                if start > 0:
                    lstm_init = self.rl_data_map[i][keys[start - 1]].lstm_info
                else:
                    lstm_init = zero_lstm
                sample = self._build_lstm_chunk_sample(frames, lstm_init)
                self.m_replay_buffer[i].append(SampleData(sample=sample))

    def _clip_reward(self, reward, max=100, min=-100):
        """裁剪单帧奖励，避免极端值影响优势估计。"""
        # 奖励裁剪是稳定 PPO 的常见技巧。
        # 但如果大量 reward 都被裁到边界，说明奖励设计量级不合适，应回到 reward_process 调整。
        if reward > max:
            reward = max
        elif reward < min:
            reward = min
        return reward

    def __len__(self):
        """返回当前缓存帧数最多的 agent 的帧数。"""
        return max([len(agent_samples) for agent_samples in self.rl_data_map])

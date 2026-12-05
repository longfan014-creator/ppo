#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

PPO 示例算法的集中配置 (V8 = 队友 Phase 2 基础 + GPU 加速 + K_epochs 复用)。

V8 相对队友版的增量 (不改 sample 协议、不改 reward、不改 model 架构):
  1. PPO_EPOCHS × NUM_MINI_BATCHES: 单 batch 复用提升, 配合 KL 早停防 off-policy 过深;
     算法层改动, 但样本字段顺序/维度完全不变, 不影响 actor / FrameCollector 协议。
  2. AMP (fp16 autocast + GradScaler): GPU 上吞吐 +30%~80%, 显存 -50%。
     显存空出来后, 平台/框架可以把 train_batch_size 调大 = GPU 利用率显著提升。
  3. fused Adam / cuDNN benchmark / TF32: 单卡免费加速。
  4. learner 多线程: actor 仍保 1 线程不抢 CPU。
  5. torch.compile: PyTorch 2.0+ 自动编译 train forward (失败回退 eager)。
  6. pinned memory: H2D 拷贝与 compute 重叠。
  7. 动态召唤师技能选择: 根据对手英雄静态查表 (鲁班/狄仁杰各自最优选)。
  8. 监控面板精简到 28 个: 按"判断问题"分组, 不要混杂调试指标。

这里的维度配置必须与特征工程、动作空间、样本拼接顺序和模型输入输出保持一致。
"""


class GameConfig:
    """对局和奖励相关配置。"""

    # ========================== 奖励预算（典型一局 EPISODE_FRAMES_REF≈1.5 万帧）==========================
    # 终局：workflow 局末注入 WIN/LOSE_REWARD，须 > 典型「每帧塑形」累计（塑形随帧数线性涨）
    # 主任务：tower_hp_point 仅对「点塔/残血推塔」给满额；兵线磨塔、残血送塔衰减
    # 每帧塑形：forward/attack/defend/overextend/wall，目标整局合计约 6~15（按 30% 激活率粗算）
    # 稀疏：击杀/死亡/生存，单局几项，单项不超过 |WIN_REWARD| 的一半
    # 详见 docs/superpowers/specs/2026-05-20-reward-design.md
    EPISODE_FRAMES_REF = 15000     # 平台实测典型局长；调每帧权重时按此帧数估累计
    WIN_REWARD = 20.0              # 胜方终局奖励（仅最后一帧注入 reward_sum）
    LOSE_REWARD = -20.0            # 败方终局惩罚

    REWARD_WEIGHT_DICT = {
        # --- 主任务（零和帧差分）---
        "tower_hp_point": 4.0,     # 推塔主梯度；配合点塔门控，防送命换塔
        "hp_point": 1.5,           # 对线血量零和
        # --- 稀疏：战斗与生存 ---
        "kill_hero": 1.0,          # 击杀敌方英雄 +1/次
        "death_hero": 2.5,         # 我方死亡 raw=-1/次 → -2.5
        "cake_partial": 0.8,       # 神符部分回血，局内≤4 次
        "regen_skill": 0.5,        # 恢复技能，局内≤6 次
        "recall_success": 1.5,     # 回城满血，局内≤3 次
        # --- 每帧塑形（相对 5k 局预算再÷~3，适配 1.5 万帧）---
        "forward": 0.0012,         # ~0.0012/帧×35%×15k ≈ 6
        "attack_tower": 0.04,        # 点塔 0.05×0.04=0.002/帧×20%×15k ≈ 6
        "defend_tower": 0.05,        # 守塔靠近，稀疏触发
        "overextend": 0.06,          # × OVEREXTEND_PENALTY_RAW(-0.2)≈-0.012/帧；2k 帧≈-24
        "wall_proximity": 0.3,       # 贴墙惩罚
        # --- 发育与对拼（差分，小）---
        "money": 0.0015,             # 金币差分，可 farm_decay
        "exp": 0.0015,               # 经验差分，可 farm_decay
        "ep_rate": 0.08,             # 蓝量比例差分
        "hurt_to_hero": 0.015,     # 对英雄伤害差分
        "last_hit": 0.12,          # 补刀，可 farm_decay
    }
    MONEY_NORM = 10000             # 金币归一化分母，与特征一致
    EXP_NORM = 2000                # 经验归一化分母，与特征一致
    FORWARD_LANE_TOLERANCE = 7000  # forward：偏离理想兵线 z 的容忍距离(原始坐标)
    FORWARD_SOFT_BAND = 12000      # forward：超出容忍带后的软衰减带宽
    WALL_PROXIMITY_THRESHOLD = 0.1 # 归一化墙距低于此阈值时触发贴墙惩罚
    WALL_PROXIMITY_PENALTY_COEF = 0.15  # 贴墙惩罚强度系数
    TIME_SCALE_ARG = 0             # 奖励随帧号衰减；0=不衰减
    MODEL_SAVE_INTERVAL = 1800     # workflow 保存模型间隔(秒)

    # --- Phase 2: 情境系数（farm_decay）---
    FARM_DECAY_FACTOR = 0.25       # 敌塔下非点塔/过度深入时，发育与 forward 奖励乘此系数
    HP_OVEREXTEND_THRESHOLD = 0.35 # hp 比例低于此值且在敌塔射程内视为 overextend
    HP_FORWARD_MIN = 0.85          # hp 比例高于此值才给 forward 奖励

    # --- tower_hp_point：敌塔掉血归因门控（无「谁打的」字段，用点塔+血量近似）---
    TOWER_HP_PASSIVE_SCALE = 0.2   # 未点敌外塔时，敌塔掉血只计 20%（兵线/他人磨塔）
    TOWER_HP_PUSH_FULL_HP = 0.55   # hp≥此比例时推塔掉血给满额系数
    TOWER_HP_PUSH_MIN_HP = 0.30    # hp≤此比例时推塔掉血系数降至 LOW_HP_SCALE
    TOWER_HP_LOW_HP_SCALE = 0.15   # 大残推塔仍可有微弱正反馈，但远低于满血点塔
    TOWER_HP_OVEREXTEND_SCALE = 0.25  # overextend 时再乘，抑制残血塔下硬送

    # --- Phase 2: 生存 — 神符 ---
    CAKE_HEAL_DIST = 2500          # 英雄到己方神符固定点的最大距离(判吃符)
    CAKE_MATCH_RADIUS = 2000       # frame cakes 与固定点匹配半径，同 CakeProcess
    CAKE_HP_DELTA_MIN = 0.02       # 吃符：单帧 hp 比例最小涨幅
    CAKE_HP_DELTA_MAX = 0.22       # 吃符：单帧 hp 比例最大涨幅(排除回城一口满)
    CAKE_HP_BEFORE_MAX = 0.85      # 吃符前 hp 须低于此比例
    CAKE_EPISODE_MAX = 4           # 单局最多计几次 cake_partial
    CAKE_COOLDOWN_FRAMES = 120     # 两次 cake_partial 最小间隔帧数
    CAKE_CRITICAL_HP = 0.35        # 低于此比例时吃符奖励乘 CRITICAL_SCALE
    CAKE_CRITICAL_SCALE = 0.3      # 大残时吃符奖励缩放(鼓励回城而非只蹲符)

    # --- Phase 2: 生存 — 恢复技能(Heal Skill，buff 10010) ---
    BUFF_ID_REGEN_SKILL = 10010    # 恢复技能持续 buff 的 config_id
    REGEN_HP_BEFORE_MAX = 0.50     # 触发恢复技能奖励前 hp 上限
    REGEN_HP_DELTA_MIN = 0.05      # 无 buff 时凭 hp 跳变判定的最小涨幅
    REGEN_HP_DELTA_MAX = 0.40      # 无 buff 时凭 hp 跳变判定的最大涨幅
    REGEN_EPISODE_MAX = 6          # 单局最多计几次 regen_skill
    REGEN_COOLDOWN_FRAMES = 90     # 两次 regen_skill 最小间隔帧数
    REGEN_CRITICAL_HP = 0.35       # 低于此比例时 regen 奖励乘 CRITICAL_SCALE
    REGEN_CRITICAL_SCALE = 0.5     # 大残或敌塔下恢复技能奖励缩放

    # --- Phase 2: 生存 — 回城 ---
    BUFF_ID_SPRING_HEAL = 90015    # 泉水/基地回复 buff(辅助判定，可选)
    RECALL_HP_BEFORE_MAX = 0.60    # 回城成功判定：过程前 hp 须低于此比例
    RECALL_HP_AFTER_MIN = 0.90     # 回城成功：到家后 hp 须达到此比例
    RECALL_WINDOW_FRAMES = 300     # 从低血回升起算的回城成功最长帧窗口
    RECALL_HOME_DIST = 4000        # 到己方神符点或己方外塔的距离上限(判到家)
    RECALL_EPISODE_MAX = 3         # 单局最多计几次 recall_success

    # --- Phase 2: 塑形常量 ---
    ATTACK_TOWER_SHAPING = 0.05    # 每帧 attack_tower 原始值(点在敌外塔)
    DEFEND_TOWER_SHAPING = 0.05    # 每帧 defend_tower 原始值(守塔靠近)
    OVEREXTEND_PENALTY_RAW = -0.2  # 过度深入每帧 raw；配合 1.5 万帧与 overextend 权重防累计爆表
    HURT_TO_HERO_NORM = 5000       # total_hurt_to_hero 归一化分母

    # --- Phase 2: 滞后 self-play 对手 ---
    OPPONENT_LAG_STEPS = (1, 2) # 对手随机加载 latest-N 的 N 候选
    OPPONENT_LAG_MIN_CKPTS = 3     # 模型池至少几个 ckpt 才启用滞后(否则双方 latest)

    # workflow/monitor 按局累计上报的奖励子项名
    MONITOR_REWARD_KEYS = (
        "tower_hp_point",
        "kill_hero",
        "death_hero",
        "hurt_to_hero",
        "cake_partial",
        "regen_skill",
        "recall_success",
        "overextend",
        "attack_tower",
        "defend_tower",
    )


class DimConfig:
    """模型输入特征维度配置。"""

    DIM_OF_FEATURE = [348]         # 单帧 entity raw 总维(含 global 10)，须与特征管线一致


class Config:
    """模型、算法、样本格式的核心超参数。"""

    NETWORK_NAME = "network_entity_v2"  # 保存/加载的模型名，切换架构时须改

    LSTM_TIME_STEPS = 16           # 每条训练样本包含的连续帧数(BPTT 长度)
    LSTM_UNIT_SIZE = 512           # LSTM 隐状态维度，与样本末尾 lstm 字段一致
    LSTM_INPUT_DIM = 128           # 送入 LSTM 的 trunk 特征维度
    VALUE_CLIP_EPS = 0.2           # PPO value clipping 的 ε
    ATTN_NUM_HEADS = 4             # entity self-attention 头数
    TARGET_HEAD_INDEX = 5          # 目标选择分支在 label 列表中的下标

    # seri_vec = entity_raw(348) + mask(30) + legal_action(85) = 463
    SERI_VEC_SPLIT_SHAPE = [(348 + 30,), (85,)]  # 样本 feature 段与 legal 段拆分形状

    # 单帧字段维度顺序(与 Algorithm.learn / Model.compute_loss 一致)
    DATA_SPLIT_SHAPE = [
        463,              # 0  seri_vec = feature + legal_action
        1,                # 1  reward_sum
        1,                # 2  advantage
        1,                # 3  label_0 which_button
        1,                # 4  label_1 move_x
        1,                # 5  label_2 move_z
        1,                # 6  label_3 skill_x
        1,                # 7  label_4 skill_z
        1,                # 8  label_5 target
        12,               # 9  old_prob_0
        16,               # 10 old_prob_1
        16,               # 11 old_prob_2
        16,               # 12 old_prob_3
        16,               # 13 old_prob_4
        9,                # 14 old_prob_5 target(压缩后)
        1,                # 15 weight_0
        1,                # 16 weight_1
        1,                # 17 weight_2
        1,                # 18 weight_3
        1,                # 19 weight_4
        1,                # 20 weight_5
        1,                # 21 is_train
        1,                # 22 v_old 采样时价值( value clip )
        LSTM_UNIT_SIZE,   # 23 lstm_cell 片段初态
        LSTM_UNIT_SIZE,   # 24 lstm_hidden 片段初态
    ]

    INIT_LEARNING_RATE_START = 1e-3  # Adam 初始学习率
    TARGET_LR = 1e-4                 # 线性衰减目标学习率
    TARGET_STEP = 5000               # 学习率衰减完成步数

    BETA_START = 0.025               # 熵正则系数初值(鼓励探索)
    LOG_EPSILON = 1e-6               # log 概率下界，防 log(0)

    LABEL_SIZE_LIST = [12, 16, 16, 16, 16, 9]  # 六分支动作空间：按键/移动x/z/技能x/z/目标
    IS_REINFORCE_TASK_LIST = [       # 各分支是否参与 policy gradient
        True,   # which_button
        True,   # move_x
        True,   # move_z
        True,   # skill_x
        True,   # skill_z
        True,   # target
    ]
    CLIP_PARAM = 0.2                 # PPO policy ratio clip 阈值
    MIN_POLICY = 0.00001               # masked softmax 最小概率下界
    TARGET_EMBED_DIM = 32            # 旧版 target embed 维(Stage2 用 Hybrid head)

    LEGAL_ACTION_SIZE_LIST = LABEL_SIZE_LIST.copy()  # 环境原始 legal 各分支维
    LEGAL_ACTION_SIZE_LIST[-1] = LEGAL_ACTION_SIZE_LIST[-1] * LEGAL_ACTION_SIZE_LIST[0]  # 目标分支 12*9

    GAMMA = 0.995                    # GAE 折扣因子
    LAMDA = 0.95                     # GAE λ

    USE_GRAD_CLIP = True             # 是否梯度裁剪
    GRAD_CLIP_RANGE = 0.5            # 梯度裁剪最大范数

    ENTITY_SLOTS = {
        "hero": 2,       # 英雄槽：我方+敌方
        "tower": 6,      # 塔槽：双方外塔/水晶/泉水等
        "soldier": 10,   # 小兵槽
        "monster": 2,    # 野怪槽
        "bullet": 8,     # 子弹槽
        "cake": 2,       # 神符槽：己方侧+敌方侧
    }
    ENTITY_RAW_DIMS = {
        "hero": 34,      # 每英雄 raw 维(含推塔/塔仇恨等)
        "tower": 13,     # 每塔 raw 维(含 targeting_main_hero)
        "soldier": 10,
        "monster": 8,
        "bullet": 8,
        "cake": 6,
    }
    ENTITY_EMB_DIM = 64              # 每个 entity token 编码维度
    GLOBAL_RAW_DIM = 10              # global 特征维(含 in_enemy_outer_tower_range)
    GLOBAL_EMB_DIM = 32              # global token 编码维度
    TRUNK_HIDDEN = [512, 256]        # trunk MLP 隐层
    MAP_HALF = 30000                 # 地图半边长，用于墙距/坐标归一化

    NUM_ENTITY_TOKENS = sum(ENTITY_SLOTS.values()) + 1  # attention 序列长度(entities+global)
    SAMPLE_DIM = sum(DATA_SPLIT_SHAPE[:-2]) * LSTM_TIME_STEPS + sum(DATA_SPLIT_SHAPE[-2:])  # 扁平样本总维 10048
    SAMPLE_FIELD_IS_TRAIN_IDX = 21   # DATA_SPLIT_SHAPE 中 is_train 字段下标
    SAMPLE_FIELD_V_OLD_IDX = 22      # DATA_SPLIT_SHAPE 中 v_old 字段下标

    # ========================================================================
    # V8 训练加速 & 样本利用率 (在队友 K=1 基础上新增, 不改 sample 协议)
    # ========================================================================
    AGENT_VERSION = "v8"

    # ---- PPO K_epochs × mini-batch + KL 早停 ----
    # 单 batch 由队友的 1 次梯度更新增至 PPO_EPOCHS × NUM_MINI_BATCHES = 4 次,
    # 在 actor 采样不变的前提下样本利用率 ×4。
    # KL 早停在 |approx_kl| 超阈值时立即终止剩余 epochs, 防止 off-policy 过深导致
    # value loss / policy loss 爆涨。
    PPO_EPOCHS = 2                       # 单 batch 复用次数; reward 改动后若 KL 频繁触发可降至 1
    NUM_MINI_BATCHES_TARGET = 2          # 每 epoch 切几份 mini-batch
    MIN_MB_SIZE = 32                     # 每个 mini-batch 至少包含的 sample 行数
    TARGET_KL = 0.02                     # KL 早停阈值基准
    KL_STOP_FACTOR = 1.5                 # 实际阈值 = TARGET_KL × KL_STOP_FACTOR = 0.03

    # ---- GPU 加速 (云端单卡, 平台版本不可控, 全部需要兜底) ----
    USE_AMP = True                       # fp16 autocast + GradScaler, GPU 上吞吐 +30%~80%
    USE_FUSED_OPTIMIZER = True           # GPU + PyTorch >=1.13 上 Adam(fused=True), 老版本回退
    USE_CUDNN_BENCHMARK = True           # 训练 shape 固定时 cuDNN 自动选最快 kernel
    USE_TF32 = True                      # A100/H100 上免费提速, 老卡自动忽略
    USE_TORCH_COMPILE = True             # PyTorch 2.0+ 编译 forward, 失败自动回退到 eager
    TORCH_COMPILE_MODE = "reduce-overhead"
    USE_PINNED_MEMORY = True             # actor → learner H2D 拷贝与 compute 重叠
    LEARNER_NUM_THREADS = 4              # learner 进程线程数 (actor 仍保 1)

    # ---- 稳定性兜底 ----
    SKIP_NONFINITE_LOSS = True           # total_loss 非有限时跳过本 step
    SKIP_NONFINITE_GRAD = True           # unscale 后梯度非有限则跳过


# 类体内无法引用 LSTM_TIME_STEPS 生成 data_shapes，故在类外赋值
Config.data_shapes = tuple(
    [[v * Config.LSTM_TIME_STEPS] for v in Config.DATA_SPLIT_SHAPE[:-2]]  # 前 23 项 ×16 帧
    + [[v] for v in Config.DATA_SPLIT_SHAPE[-2:]]  # lstm 初态各一份
)

# Tier 4 自检：特征/ legal / 样本维一致性，启动失败即报错
_expected_raw = sum(
    Config.ENTITY_SLOTS[t] * Config.ENTITY_RAW_DIMS[t] for t in Config.ENTITY_SLOTS
) + Config.GLOBAL_RAW_DIM
_expected_mask = sum(Config.ENTITY_SLOTS.values())
_expected_legal = (
    sum(Config.LEGAL_ACTION_SIZE_LIST[:-1])
    + Config.LEGAL_ACTION_SIZE_LIST[-1] // Config.LABEL_SIZE_LIST[0]
)
expected_seri_vec = _expected_raw + _expected_mask + _expected_legal
assert Config.SERI_VEC_SPLIT_SHAPE[0][0] == _expected_raw + _expected_mask, (
    f"SERI_VEC_SPLIT_SHAPE raw+mask: {Config.SERI_VEC_SPLIT_SHAPE[0][0]} != {_expected_raw + _expected_mask}"
)
assert Config.SERI_VEC_SPLIT_SHAPE[1][0] == _expected_legal, (
    f"SERI_VEC_SPLIT_SHAPE legal: {Config.SERI_VEC_SPLIT_SHAPE[1][0]} != {_expected_legal}"
)
assert Config.DATA_SPLIT_SHAPE[0] == expected_seri_vec, (
    f"DATA_SPLIT_SHAPE[0]: {Config.DATA_SPLIT_SHAPE[0]} != {expected_seri_vec}"
)
assert Config.SAMPLE_DIM == sum(Config.DATA_SPLIT_SHAPE[:-2]) * Config.LSTM_TIME_STEPS + sum(
    Config.DATA_SPLIT_SHAPE[-2:]
)

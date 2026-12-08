<div align="center">

# ⚔️ Honor of Kings 1v1 — Entity-Attention PPO Agent (V8)

**面向腾讯开悟（Tencent KaiwuDRL）《王者荣耀》1v1（`hok1v1`）的实体注意力 + LSTM 深度强化学习智能体**

[![Platform](https://img.shields.io/badge/Platform-Tencent%20KaiwuDRL-0052D9?style=flat-square)](https://aiarena.tencent.com/)
[![Environment](https://img.shields.io/badge/Env-Honor%20of%20Kings%201v1-FF6A00?style=flat-square)](https://github.com/longfan014-creator/ppo)
[![Algorithm](https://img.shields.io/badge/Algorithm-PPO%20V8%20(K%3D2%20%C3%97%20MB%3D2)-2EA44F?style=flat-square)](#v8-训练算法与-gpu-加速)
[![Architecture](https://img.shields.io/badge/Backbone-Entity--Attention%20%2B%20LSTM-7B61FF?style=flat-square)](#网络架构与数据流)
[![PyTorch](https://img.shields.io/badge/PyTorch-AMP%20%7C%20TF32%20%7C%20Compile-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#全栈-gpu-加速与自动回退)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-12%2C177%20Steps-blue?style=flat-square)](#预训练权重与续训)

[核心亮点](#核心亮点) · [网络架构](#网络架构与数据流) · [V8 算法升级](#v8-训练算法与-gpu-加速) · [奖励与自博弈](#phase-2-情境门控奖励与滞后自博弈) · [超参数速查](#核心维度与超参数速查) · [模型权重](#预训练权重与续训) · [快速联调](#运行环境与本地联调) · [目录结构](#仓库目录结构)

</div>

---

> [!NOTE]
> 本仓库基于腾讯开悟（**KaiwuDRL**）竞赛框架构建，包含核心的 **V8 Stage 2 Entity-Attention + LSTM PPO** 算法实现（`agent_ppo`）、自定义算法扩展骨架（`agent_diy`）、分布式训练配置（`conf/`）以及云端任务产出的模型权重（`ckpt/`）。
> 深入的 `10,048` 维样本协议字段排布与 28 项监控面板诊断标准，请参阅 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 核心亮点

| 维度 | 关键设计 | 核心收益 |
| --- | --- | --- |
| **结构化实体感知** | 将单帧战场拆解为 **31 个结构化 Token**（英雄 / 防御塔 / 小兵 / 野怪 / 子弹 / 神符 / 全局），经独立 `EntityEncoder` 投影至 64 维 | 消除传统扁平 MLP 的槽位顺序敏感问题，清晰表征多实体空间与仇恨关系 |
| **双层注意力 + 时序主干** | `4-Head Self-Attention` 建模全局实体交互 → `Hero Cross-Attention` 以我方英雄为 Query 聚合上下文 → `512d LSTM`（16 帧 BPTT） | 兼顾局部微操反应与跨帧冷却、走位及兵线推进时序决策 |
| **混合目标决策头** | 6 分支离散动作空间（按键 / 移动 / 技能方向 / 目标），目标分支通过 `HybridTargetHead` 融合主干特征与 **9 个实体槽位 Embedding** | 让目标选择直接“看见”对应单位的注意力表征，并由 Masked Softmax 保证动作合法 |
| **V8 样本复用 × GPU 加速** | `PPO_EPOCHS=2 × MiniBatch=2`（4× 梯度更新）配合 `KL Early Stopping`；集成 `AMP fp16`、`fused Adam`、`TF32`、`torch.compile` | 保持 `10,048` 维样本协议零改动的前提下显著提升样本利用率与单卡吞吐 |
| **情境门控奖励 & 滞后自博弈** | 敌塔掉血按点塔/血量/越塔状态动态门控，防残血塔下硬送；对手池滞后 `1–2` 步采样 + 鲁班/狄仁杰四阵容轮换 | 缓解策略循环遗忘，引导智能体在“安全发育—换血消耗—稳健推塔”间建立均衡策略 |

---

## 网络架构与数据流

模型标识为 `network_entity_v2`（定义于 [`agent_ppo/model/model.py`](agent_ppo/model/model.py)），完整推理与训练前向流程如下：

```mermaid
flowchart TD
    subgraph S1["1. 帧特征与实体编码 (EntityFeatureProcess)"]
        A["Frame State 原始游戏帧"] --> B["348d Entity Raw + 30d Valid Mask + 85d Legal Mask"]
        B --> C1["6 类独立 EntityEncoder (30 Tokens × 64d)"]
        B --> C2["GlobalEncoder (1 Token × 64d)"]
    end

    subgraph S2["2. 双层实体注意力交互"]
        C1 --> D["EntitySelfAttentionBlock (4-Head MHA + FFN)"]
        C2 --> D
        D --> E["HeroCrossAttentionBlock (My Hero Query → 30 Context Tokens)"]
        E --> F["Concat [my_hero, hero_context] (128d)"]
    end

    subgraph S3["3. 时序记忆主干"]
        F --> G["Single-Layer LSTM (hidden=512, BPTT=16 steps)"]
    end

    subgraph S4["4. 六分支 Masked 策略头与价值头"]
        G --> H1["5 Policy Heads: button(12), move_x/z(16), skill_x/z(16)"]
        G --> H2["HybridTargetHead: trunk(512) + 9 Target Slot Embs → 9 logits"]
        D -.->|"9 槽位实体 Embedding"| H2
        G --> H3["Value Head: V(s) + Clipped Value Loss (ε=0.2)"]
    end
```

### 31 个实体 Token 组成

| 实体类型 | 槽位数 | 单槽维度 | 展平 Raw 维 | 核心特征内容 |
| --- | :---: | :---: | :---: | --- |
| `hero` | 2 | 34 | 68 | 槽 0 我方 / 槽 1 敌方英雄属性、位置、技能状态、推塔与塔仇恨交互特征 |
| `tower` | 6 | 13 | 78 | 双方防御塔、水晶、泉水等机关状态（含 `targeting_main_hero` 仇恨标记） |
| `soldier` | 10 | 10 | 100 | 双方兵线小兵位置、血量与阵营信息 |
| `monster` | 2 | 8 | 16 | 河道/野区野怪槽位特征 |
| `bullet` | 8 | 8 | 64 | 飞行子弹与技能投射物轨迹特征 |
| `cake` | 2 | 6 | 12 | 己方侧与敌方侧回血神符位置与刷新状态 |
| `global` | 1 | 10 | 10 | 全局对局状态（含是否处于敌方外塔射程内等关键标量） |
| **合计** | **31 Tokens** | — | **348** | 拼接 30 维 Entity Mask + 85 维压缩 Legal Action = **463 维 `seri_vec`** |

> **目标分支（`HybridTargetHead`）**：将 512 维 LSTM 输出与经过 Self-Attention 后的 9 个目标槽位表征（`0`: 可学习 `none_embedding`，`1`: 敌方英雄，`2`: 我方英雄，`3–6`: 前 4 个小兵槽，`7`: 敌方防御塔，`8`: 野怪槽）联合拼接打分，并结合动态合法动作掩码执行 Masked Softmax 采样。

---

## V8 训练算法与 GPU 加速

在保持 `actor ↔ learner` 的 `10,048` 维样本通信协议与 Reverb 样本池完全兼容的前提下，V8 在 [`agent_ppo/algorithm/algorithm.py`](agent_ppo/algorithm/algorithm.py) 与 [`agent_ppo/agent.py`](agent_ppo/agent.py) 中引入两层核心升级：

### PPO 样本复用与训练稳定性

- **不破坏时序的 Mini-Batch 复用**：每个大 Batch（`train_batch_size = 1024`）执行 `PPO_EPOCHS = 2` × `NUM_MINI_BATCHES_TARGET = 2`（共 4 次梯度更新，按 `MIN_MB_SIZE = 32` 动态保护）；仅沿 `batch` 维做 `randperm` + `index_select`，完整保留每条样本内的 16 帧 LSTM 连续切片。
- **整批 Masked Advantage 归一化**：在进入 epoch 循环前，仅对 `is_train > 0.5` 的有效存活帧统计整批优势均值与方差，消除小 mini-batch 归一化方差抖动。
- **KL 早停防漂移**：每个 epoch 结束后计算 `mean(|approx_kl|)`，若超过 `TARGET_KL × KL_STOP_FACTOR = 0.03` 即提前终止本 batch 剩余 epoch。
- **全链路数值保护**：同时启用 Policy Ratio Clipping（`ε = 0.2`，ratio 限幅 `[0, 3]`）、Clipped Value Loss（`ε = 0.2`）、梯度范数裁剪（`0.5`）及非有限 Loss / Grad 自动跳过计数；`LambdaLR` 按外层 `learn_call_count` 步进，确保多 epoch 不会错误加速学习率衰减。

### 全栈 GPU 加速与自动回退

所有加速开关集中在 [`agent_ppo/conf/conf.py`](agent_ppo/conf/conf.py)，面对不同云端 PyTorch / CUDA 版本或本地 CPU 调试环境均可**安全自动回退**：

| 优化项 | 配置开关 | 作用与回退策略 |
| --- | --- | --- |
| 混合精度训练 | `USE_AMP = True` | `fp16` `autocast + GradScaler`，大幅降低显存占用并提升吞吐；CPU 自动关闭 |
| 融合优化器 | `USE_FUSED_OPTIMIZER = True` | CUDA + PyTorch ≥ 1.13 自动启用 `Adam(fused=True)`，老版本自动回退标准 Adam |
| 图编译加速 | `USE_TORCH_COMPILE = True` | PyTorch 2.0+ 编译训练前向（`mode="reduce-overhead"`），编译异常自动回退 eager |
| 异步数据搬运 | `USE_PINNED_MEMORY = True` | Pinned memory + `non_blocking` H2D 拷贝，与计算流水重叠 |
| 底层算子调优 | `USE_CUDNN_BENCHMARK` / `USE_TF32` | 固定 shape 下自动选择最优 cuDNN kernel，Ampere+ GPU 自动开启 TF32 |
| 进程线程配比 | `LEARNER_NUM_THREADS = 4` | Learner 适度多线程，Actor 保持单线程避免抢占仿真 CPU |

---

## Phase 2 情境门控奖励与滞后自博弈

### 情境门控奖励塑形（`agent_ppo/feature/reward_process.py`）

围绕约 `15,000` 帧典型单局长度进行预算对齐，重点解决传统 MOBA 强化学习常见的“残血顶塔硬送”与“刷回血分”退化问题：

| 奖励类别 | 核心子项与权重 | 门控 / 防刷分机制 |
| --- | --- | --- |
| **推塔与血量主任务** | `tower_hp_point (4.0)`、`hp_point (1.5)` | 敌塔掉血按**是否主动点塔 / 自身血量比例 / 是否越塔（overextend）**多层缩放（未点塔仅计 `20%`，残血最低降至 `15%`，越塔再乘 `0.25`）；己塔受损全额计罚 |
| **稀疏战斗与生存** | `kill_hero (+1.0)`、`death_hero (-2.5)`、`cake_partial (+0.8)`、`regen_skill (+0.5)`、`recall_success (+1.5)` | 神符（≤4 次/局，CD 120 帧）、恢复技能（≤6 次/局，CD 90 帧）、回城满血（≤3 次/局）均设冷却与局内次数上限；大残吃符奖励缩放以鼓励安全回城 |
| **每帧塑形与情境衰减** | `forward`、`attack_tower`、`defend_tower`、`overextend`、`wall_proximity`、`money/exp/last_hit` | 当英雄位于敌塔射程内且非点塔，或低血（`hp < 0.35`）过度深入时，发育与推进类奖励统一乘以 `FARM_DECAY_FACTOR = 0.25` |
| **终局胜负奖惩** | `terminated` 局末帧注入 | 对局正常结束时向最后一帧写入胜负奖惩，保证长期推塔获胜目标压过每帧塑形累计 |

### 滞后自博弈与动态阵容（`agent_ppo/workflow/train_workflow.py`）

- **Lagged Self-Play**：模型池累计达到 `OPPONENT_LAG_MIN_CKPTS = 3` 个历史权重后，对手随机从滞后 `1–2` 步的历史 Checkpoint 采样加载（[`model_pool_helper.py`](agent_ppo/workflow/model_pool_helper.py)），有效抑制纯最新自博弈的策略震荡。
- **四阵容轮换 + 召唤师技能自适应**：在 **鲁班七号（`112`）** 与 **狄仁杰（`133`）** 的全部 4 种蓝红对阵组合间打乱轮换，并由 `init_config` 根据双方英雄查表选择最优召唤师技能（如鲁班对阵狄仁杰选用 **净化 `80107`**，其余对阵默认 **闪现 `80115`**）。

---

## 核心维度与超参数速查

| 配置项 | 数值 / 策略 | 代码位置 |
| --- | --- | --- |
| 模型版本标识 | `network_entity_v2` / `AGENT_VERSION = "v8"` | [`agent_ppo/conf/conf.py`](agent_ppo/conf/conf.py) |
| 单帧 `seri_vec` 维度 | **463**（`348` raw + `30` mask + `85` legal） | `Config.SERI_VEC_SPLIT_SHAPE` |
| 训练样本总维 `SAMPLE_DIM` | **10,048**（16 帧序列字段 + 512 `c0` + 512 `h0`） | `Config.SAMPLE_DIM`（启动自动 `assert` 自检） |
| 6 分支动作空间 | `[12, 16, 16, 16, 16, 9]` | `Config.LABEL_SIZE_LIST` |
| 折扣因子 / GAE | `GAMMA = 0.995`，`LAMDA = 0.95` | `Config.GAMMA`, `Config.LAMDA` |
| 裁剪 / 熵正则 | `CLIP_PARAM = 0.2`，`VALUE_CLIP_EPS = 0.2`，`BETA_START = 0.025` | `Config` |
| 学习率调度 | Adam `1e-3 → 1e-4`（5,000 次 `learn()` 线性衰减） | [`agent_ppo/agent.py`](agent_ppo/agent.py) |
| Batch 与样本复用 | `train_batch_size = 1024`，`PPO_EPOCHS = 2`，`NUM_MINI_BATCHES_TARGET = 2` | [`conf/configure_app.toml`](conf/configure_app.toml), `Config` |
| Reverb 样本池 | 容量 `3000`，`preload_ratio = 0.2`，`SampleToInsertRatio = 3` | [`conf/configure_app.toml`](conf/configure_app.toml) |
| 训练监控面板 | **28 项**按问题分组指标（KL / Clip / Grad / 奖励分项 / 生存事件） | [`agent_ppo/conf/monitor_builder.py`](agent_ppo/conf/monitor_builder.py) |

---

## 预训练权重与续训

仓库 `ckpt/` 目录随附云端竞赛任务（`task_id: 162964`）产出的两份模型权重与元数据：

| 权重文件 | 训练步数 | 大小 | 元数据说明 |
| --- | ---: | ---: | --- |
| [`ckpt/model.ckpt-12177.pkl`](ckpt/model.ckpt-12177.pkl) | **12,177** | ~6.50 MB | 完整竞赛训练权重（累计训练 `32,962 s` ≈ `9.16 h`，见 [`ckpt/kaiwu.json`](ckpt/kaiwu.json)） |
| [`ckpt/model.ckpt-2709.pkl`](ckpt/model.ckpt-2709.pkl) | **2,709** | ~2.55 MB | 早期中间阶段权重，可用于对比演进或作为滞后对手 |

如需基于已有权重继续训练，将目标 `.pkl` 复制至 `agent_ppo/ckpt/`（**保持原文件名不变**），并在 [`conf/configure_app.toml`](conf/configure_app.toml) 中修改：

```toml
preload_model = true
preload_model_dir = "{agent_name}/ckpt"
preload_model_id = 12177
```

---

## 运行环境与本地联调

> [!IMPORTANT]
> 本项目为 **腾讯开悟（Tencent AI Arena / KaiwuDRL）** 竞赛算法包，运行时依赖平台提供的闭源《王者荣耀》1v1 环境镜像及 `kaiwudrl`、`tools`、`common_python` 框架包，无法在脱离平台镜像的普通本地环境中独立启动仿真。

在开悟云端实例或官方开发容器内，可直接通过 [`train_test.py`](train_test.py) 验证完整前向、采样、GAE 打包与 Learner 更新链路：

```bash
# 1. 本地快速联调（小样本池、batch=2、单局上限 1000 帧）
python train_test.py

# 2. 开启 Stage-1 特征分布、走位/贴墙指标与单步 PPO 详细调试日志
STAGE1_DEBUG=1 python train_test.py
```

---

## 仓库目录结构

<details open>
<summary>点击展开 / 折叠完整目录树</summary>

```text
ppo/
├── README.md                          # 项目展示与总览文档
├── docs/
│   └── ARCHITECTURE.md                # 31-Token 编码、10,048 维样本协议与 28 项监控排查手册
├── train_test.py                      # KaiwuDRL 本地快速联调入口
├── kaiwu.json                         # 对手模型池配置（model_pool）
├── conf/
│   ├── algo_conf_hok1v1.toml          # ppo / diy 的 actor、learner、aisrv 与 workflow 绑定
│   ├── app_conf_hok1v1.toml           # KaiwuDRL 异步分布式策略绑定
│   └── configure_app.toml             # Reverb 样本池、批大小、模型同步与预加载配置
├── agent_ppo/                         # 核心 V8 Entity-Attention PPO 智能体（~3,768 行 Python）
│   ├── agent.py                       # Agent 封装、GPU 加速初始化、Masked 动作采样、模型存取
│   ├── algorithm/algorithm.py         # V8 PPO Learner（K_epochs × mini-batch + AMP + KL 早停）
│   ├── model/model.py                 # Entity-Token Self/Cross-Attention + LSTM + HybridTargetHead
│   ├── workflow/
│   │   ├── train_workflow.py          # 分布式对局循环、四阵容轮换、评估控制与监控上报
│   │   └── model_pool_helper.py       # 历史 Checkpoint 扫描与滞后采样
│   ├── feature/
│   │   ├── definition.py              # ObsData/ActData/SampleData、GAE 与 16 帧打包（FrameCollector）
│   │   ├── reward_process.py          # Phase 2 情境门控奖励管理器（GameRewardManager）
│   │   └── feature_process/           # 英雄/防御塔/小兵/野怪/子弹/神符/全局 7 个处理器及 .ini 配置
│   ├── conf/
│   │   ├── conf.py                    # GameConfig / DimConfig / Config 集中超参及启动维度自检
│   │   ├── train_env_conf.toml        # 监控阵营、评估间隔（每 10 局）与对手配置
│   │   └── monitor_builder.py         # 28 项训练监控面板定义
│   └── debug/stage1_debug.py          # 特征统计、走位/贴墙指标与单步 PPO 调试日志
├── agent_diy/                         # 留作扩展的自定义算法骨架模板
├── ckpt/                              # 云端训练产出的模型权重、索引与任务元数据
│   ├── model.ckpt-12177.pkl
│   ├── model.ckpt-2709.pkl
│   ├── kaiwu.json
│   └── id_list
└── .vscode/launch.json                # VS Code 调试配置
```

</details>

---

## 说明与参考文献

- **未纳入仓库的大文件**：本地对局录像文件（`*-hok1v1_26.mp4`，约 220.89 MB）超出 GitHub 单文件 100 MB 限制，已在 [`.gitignore`](.gitignore) 中排除；公开参考论文未以 PDF 重复提交。
- **核心算法参考**：
  - John Schulman et al., *Proximal Policy Optimization Algorithms*, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) (2017)
  - John Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, [arXiv:1506.02438](https://arxiv.org/abs/1506.02438) (2015)

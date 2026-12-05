# Honor of Kings 1v1 — Entity-Attention PPO Agent (V8 / KaiwuDRL)

基于腾讯开悟（**KaiwuDRL**）框架的《王者荣耀》1v1（`hok1v1`）深度强化学习智能体实现。仓库包含核心的 **V8 Stage 2 Entity-Attention + LSTM PPO** 算法实现（`agent_ppo`）、自定义算法扩展模板（`agent_diy`）、平台训练/评估配置（`conf/`）以及训练产出的模型权重（`ckpt/`）。

> 深度网络维度、样本协议 `10048` 维排布与 28 项监控健康区间详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 核心特性

* **Entity-Token + 双层注意力 + LSTM 策略网络（`agent_ppo/model/model.py`）**
  * 将对局状态拆解为 **31 个结构化 Token**（英雄 2 + 防御塔/水晶 6 + 小兵 10 + 野怪 2 + 子弹 8 + 血包神符 2 + 全局状态 1），分别通过独立 `EntityEncoder` 映射到 64 维。
  * 经 **1 层 4 头 Self-Attention** 建模实体交互，再以**我方英雄 Token 为 Query 做 Cross-Attention** 聚合战场上下文，送入 **512 维单层 LSTM**（16 帧 BPTT 滑动窗口）捕获时序依赖。
  * **6 分支离散动作头**（按键 `12` / 移动 `x,z` 各 `16` / 技能方向 `x,z` 各 `16` / 目标 `9`），其中目标分支采用 **HybridTargetHead** 将主干特征与 9 个目标槽位实体 Embedding 联合打分，并结合动态合法动作掩码（Masked Softmax）采样。
* **V8 PPO 训练循环与 GPU 加速（`agent_ppo/algorithm/algorithm.py`、`agent_ppo/agent.py`）**
  * **样本复用 × KL 早停**：在保持样本协议不变的前提下，支持 `PPO_EPOCHS = 2` × `NUM_MINI_BATCHES_TARGET = 2`（动态按 batch 大小切分），沿 batch 维切片不破坏 16 帧 LSTM 时序连贯性；每 epoch 末当 `mean(|approx_kl|) > 0.03` 时提前停止，防止 off-policy 漂移。
  * **完整 PPO 稳定机制**：批次级 masked advantage 归一化（屏蔽死亡帧）、Value Clipping（`ε = 0.2`）、Policy Ratio Clipping（`ε = 0.2`）、梯度范数裁剪（`0.5`）及非有限 Loss/Grad 自动跳过。
  * **多级可回退 GPU 优化**：`fp16` AMP `autocast + GradScaler`、pinned memory + `non_blocking` H2D、`fused=True` Adam、`cuDNN benchmark`、`TF32` 与 `torch.compile(mode="reduce-overhead")`，在旧版 PyTorch 或 CPU 环境下均自动回退。
* **Phase 2 情境门控奖励塑形（`agent_ppo/feature/reward_process.py`）**
  * 围绕 **推塔主任务 + 对线生存** 设计：敌方外塔掉血按“是否主动点塔 / 当前血量比例 / 是否过度深入（overextend）”门控，抑制残血塔下硬送；在敌塔下非点塔或过度深入时对金币/经验/补刀/推进奖励施加 `farm_decay = 0.25` 衰减。
  * 细分稀疏生存事件（吃神符回血、恢复技能、回城满血）并设单局次数上限与冷却帧，防止刷分。
* **自博弈与对阵策略（`agent_ppo/workflow/train_workflow.py`）**
  * **滞后 Self-Play（Lagged Self-Play）**：对手从模型池随机加载滞后 1–2 步的历史 Checkpoint，缓解策略循环遗忘。
  * **四阵容轮换 + 动态召唤师技能**：在鲁班七号（`112`）与狄仁杰（`133`）的全部 4 种对阵组合间打乱轮换；`init_config` 根据双方英雄查表选择召唤师技能（如鲁班对阵狄仁杰选净化 `80107`，其余对阵默认闪现 `80115`）。

---

## 模型与数据流架构

```mermaid
flowchart TD
    A["Frame State 原始帧状态"] --> B["EntityFeatureProcess (348 raw + 30 mask + 85 legal)"]
    B --> C["Per-Type EntityEncoders + GlobalEncoder (31 Tokens x 64d)"]
    C --> D["EntitySelfAttentionBlock (4-Head MHA + FFN)"]
    D --> E["HeroCrossAttentionBlock (My Hero Query -> 30 Context Tokens)"]
    E --> F["Concat my_hero & hero_context (128d)"]
    F --> G["LSTM (hidden=512, BPTT=16 steps)"]
    G --> H1["5 Policy Heads: button(12), move_x/z(16), skill_x/z(16)"]
    G --> H2["HybridTargetHead: trunk(512) + 9 Target Slot Embs -> 9 logits"]
    D --> H2
    G --> H3["Value Head: V(s) + Value Clipping"]
```

### 核心维度与超参数速查

| 项目 | 数值 / 配置 | 定义位置 |
| --- | --- | --- |
| 模型标识 | `network_entity_v2`（Agent 版本 `v8`） | `agent_ppo/conf/conf.py` |
| 单帧 `seri_vec` 维度 | **463**（`348` raw + `30` mask + `85` compressed legal） | `Config.SERI_VEC_SPLIT_SHAPE` |
| 训练样本总维 `SAMPLE_DIM` | **10,048**（16 帧序列字段 + 512 维 `lstm_cell` + 512 维 `lstm_hidden`） | `Config.SAMPLE_DIM` |
| 六分支动作空间 | `[12, 16, 16, 16, 16, 9]` | `Config.LABEL_SIZE_LIST` |
| 折扣因子 / GAE | `GAMMA = 0.995`，`LAMDA = 0.95` | `Config.GAMMA`, `Config.LAMDA` |
| PPO 裁剪 / 熵系数 | `CLIP_PARAM = 0.2`，`VALUE_CLIP_EPS = 0.2`，`BETA_START = 0.025` | `Config` |
| 学习率调度 | Adam `1e-3 -> 1e-4`（5,000 次 `learn()` 线性衰减） | `Agent.lr_lambda` |
| Batch 与复用 | `train_batch_size = 1024`，`PPO_EPOCHS = 2`，`NUM_MINI_BATCHES_TARGET = 2` | `conf/configure_app.toml`, `Config` |
| Reverb 样本池 | 容量 `3000`，`preload_ratio = 0.2`，`SampleToInsertRatio = 3` | `conf/configure_app.toml` |

---

## 仓库目录结构

```text
ppo/
├── README.md                          # 项目说明文档
├── docs/
│   └── ARCHITECTURE.md                # 特征/样本协议、V8 算法细节与监控排查手册
├── train_test.py                      # KaiwuDRL 本地快速联调入口（小样本池、小 batch）
├── kaiwu.json                         # 对手模型池配置（model_pool）
├── conf/
│   ├── algo_conf_hok1v1.toml          # 绑定 ppo / diy 的 actor、learner、aisrv 与 workflow
│   ├── app_conf_hok1v1.toml           # KaiwuDRL 异步策略绑定
│   └── configure_app.toml             # Reverb 样本池、批大小、模型同步与预加载配置
├── agent_ppo/                         # 核心 V8 PPO 智能体实现
│   ├── agent.py                       # Agent 封装、GPU 加速初始化、Masked 动作采样、模型存取
│   ├── algorithm/algorithm.py         # V8 PPO Learner（K_epochs × mini-batch + AMP + KL 早停）
│   ├── model/model.py                 # Entity-Token Self/Cross-Attention + LSTM + HybridTargetHead
│   ├── workflow/
│   │   ├── train_workflow.py          # 分布式对局循环、评估控制、滞后自博弈、监控上报
│   │   └── model_pool_helper.py       # 历史 Checkpoint 扫描与滞后采样
│   ├── feature/
│   │   ├── definition.py              # ObsData/ActData/SampleData、GAE 与 16 帧打包（FrameCollector）
│   │   ├── reward_process.py          # Phase 2 门控奖励计算（GameRewardManager）
│   │   └── feature_process/           # 英雄/防御塔/小兵/野怪/子弹/神符/全局 7 个特征处理器及 .ini 配置
│   ├── conf/
│   │   ├── conf.py                    # GameConfig / DimConfig / Config 集中超参及启动维度自检
│   │   ├── train_env_conf.toml        # 监控视角、评估间隔（每 10 局）与自博弈配置
│   │   └── monitor_builder.py         # 28 项训练监控面板定义
│   └── debug/stage1_debug.py          # 特征统计、走位/贴墙指标与单步 PPO 调试日志
├── agent_diy/                         # 留作扩展的自定义算法骨架模板
├── ckpt/                              # 训练产出的模型权重与元数据
│   ├── model.ckpt-12177.pkl           # 12,177 步比赛任务权重（约 6.5 MB）
│   ├── model.ckpt-2709.pkl            # 2,709 步中间权重（约 2.55 MB）
│   ├── kaiwu.json                     # 模型元数据记录（hok1v1 / task 162964 / step 12177）
│   └── id_list                        # 模型池索引
└── .vscode/launch.json                # VS Code 联调启动配置
```

---

## 运行环境与联调说明

本项目为**腾讯开悟（Tencent AI Arena / KaiwuDRL）**竞赛算法代码包，运行时依赖平台侧提供的 `kaiwudrl`、`tools`、`common_python` 框架包及《王者荣耀》1v1 对战环境镜像，**本仓库本身不包含闭源游戏环境，无法在无平台环境中独立启动训练**。

在已配置好开悟开发环境（容器或云端实例）后，可通过以下入口验证链路：

```bash
# 本地快速联调（小样本池、batch=2、单局上限 1000 帧）
python train_test.py

# 开启 Stage-1 特征与单步 PPO 调试日志
STAGE1_DEBUG=1 python train_test.py
```

如需从已有权重续训，可在 `conf/configure_app.toml` 中开启 `preload_model = true`，并将 `ckpt/model.ckpt-*.pkl` 放入 `agent_ppo/ckpt/`，同时将 `preload_model_id` 设为对应步数。

---

## 说明与参考文献

* **未上传的大文件**：本地原目录中附带的 220.89 MB 对战录像文件（`*-hok1v1_26.mp4`）超过 GitHub 单文件 100 MB 限制，已在 `.gitignore` 中排除；公开参考论文未以二进制 PDF 重复提交。
* **核心算法参考**：
  * John Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347 (2017) — https://arxiv.org/abs/1707.06347
  * John Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, arXiv:1506.02438 (2015) — https://arxiv.org/abs/1506.02438

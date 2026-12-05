# 技术架构与协议明细

本文档记录 `agent_ppo`（V8 / Stage 2 Entity-Attention PPO）的特征编码、样本协议、损失函数与监控诊断标准，便于后续调参、修改特征或排查训练稳定性问题。

---

## 1. 实体 Token 编码协议（31 Tokens）

`EntityFeatureProcess`（`agent_ppo/feature/feature_process/`）每帧输出 6 类实体特征（含 mask）与 1 组全局特征，由 `Model._encode_entity_tokens` 映射为 `[B, 31, 64]` 的注意力输入序列：

| 实体类型 | 槽位数（`ENTITY_SLOTS`） | 单槽原始维（`ENTITY_RAW_DIMS`） | 展平 raw 维 | Mask 维 | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| `hero` | 2 | 34 | 68 | 2 | 槽 0 我方英雄、槽 1 敌方英雄（含推塔/塔仇恨等交互特征） |
| `tower` | 6 | 13 | 78 | 6 | 双方外塔、水晶、泉水等机关（含 `targeting_main_hero`） |
| `soldier` | 10 | 10 | 100 | 10 | 兵线小兵槽位 |
| `monster` | 2 | 8 | 16 | 2 | 野怪槽位 |
| `bullet` | 8 | 8 | 64 | 8 | 子弹/技能飞行物槽位 |
| `cake` | 2 | 6 | 12 | 2 | 己方侧与敌方侧回血神符 |
| `global` | 1（固定有效） | 10 | 10 | — | 全局特征（含是否位于敌方外塔射程内） |
| **合计** | **31 Tokens** | — | **348** | **30** | 加 85 维压缩合法动作掩码 = **463 维 `seri_vec`** |

### 目标分支 9 槽位映射（`HybridTargetHead`）
`target` 分支在经过 `EntitySelfAttentionBlock` 后提取 9 个实体槽位 Embedding，与 512 维 LSTM 主干特征拼接后由 MLP 打分：
* `0`: 可学习的 `none_embedding`（无目标）
* `1`: 敌方英雄（`hero[:, 1]`）
* `2`: 我方英雄（`hero[:, 0]`）
* `3–6`: 前 4 个小兵槽（`soldier[:, 0..3]`）
* `7`: 敌方防御塔槽（`tower[:, 3]`）
* `8`: 野怪槽（`monster[:, 0]`）

---

## 2. 样本协议（`SAMPLE_DIM = 10048`）

每条训练样本由 `FrameCollector._build_lstm_chunk_sample` 以 `LSTM_TIME_STEPS = 16` 帧滑动窗口打包，**按字段连续排列**（即 `[field_0 × 16 | field_1 × 16 | ... | field_22 × 16 | lstm_cell(512) | lstm_hidden(512)]`）：

| 下标 | 字段 | 单帧维度 | 16 帧总维 | 用途 |
| ---: | --- | ---: | ---: | --- |
| `0` | `seri_vec` | 463 | 7,408 | `entity_raw(348) + mask(30) + compressed_legal(85)` |
| `1` | `reward_sum` | 1 | 16 | GAE 回报目标（`gae + V(s_t)`），监督 Value Head |
| `2` | `advantage` | 1 | 16 | GAE 优势估计，在 Learner 外层按 `is_train` 掩码做整批归一化 |
| `3–8` | `label_0..5` | 1 × 6 | 96 | 6 分支采样离散动作 ID |
| `9–14` | `old_prob_0..5` | `12+16+16+16+16+9 = 85` | 1,360 | 采样时的旧策略概率分布 $\pi_{\text{old}}(a \mid s)$ |
| `15–20` | `weight_0..5` | 1 × 6 | 96 | 当前主动作对应的 `sub_action_mask` 分支有效权重 |
| `21` | `is_train` | 1 | 16 | 训练有效帧掩码（我方英雄存活且动作合法） |
| `22` | `v_old` | 1 | 16 | 采样时刻旧价值估计 $V_{\text{old}}(s_t)$，用于 Value Clipping |
| `23` | `lstm_cell` | 512（单份） | 512 | 16 帧窗口起始前的 LSTM `c0` |
| `24` | `lstm_hidden` | 512（单份） | 512 | 16 帧窗口起始前的 LSTM `h0` |
| **合计** | — | — | **10,048** | 启动时由 `agent_ppo/conf/conf.py` 末尾断言自动自检 |

---

## 3. V8 PPO 训练循环与损失定义

在 `agent_ppo/algorithm/algorithm.py` 与 `agent_ppo/model/model.py` 中：

1. **外层整批优势归一化**：基于完整 batch 中 `is_train > 0.5` 的有效帧计算均值与标准差，避免切分小 mini-batch 引入统计方差。
2. **动态 mini-batch 切分**：
   * `num_mb = max(1, min(NUM_MINI_BATCHES_TARGET, max(1, batch_size // MIN_MB_SIZE)))`
   * 仅沿 `batch` 维做 `randperm` + `index_select`，完整保留每条样本内 16 帧的 LSTM 时序。
3. **目标函数**：
   * **Policy Loss**：对 6 个动作分支分别在合法动作上计算 Masked Softmax，使用截断重要性比率（`ratio` 限幅至 `[0, 3]`，PPO 裁剪区间 `[1 - 0.2, 1 + 0.2]`）并按 `sub_action_weight * is_train` 加权。
   * **Value Loss**：采用 PPO Clipped Value Loss（`VALUE_CLIP_EPS = 0.2`），取未裁剪与裁剪平方误差的逐元素最大值。
   * **Entropy Bonus**：在合法动作分布上计算负熵正则（权重 `BETA_START = 0.025`）。
4. **KL 早停与异常保护**：
   * 每个 epoch 结束后检查 `mean(|approx_kl|)`，超过 `TARGET_KL * KL_STOP_FACTOR = 0.03` 即终止剩余 epoch。
   * 若出现非有限 `total_loss` 或 `unscale` 后非有限 `grad_norm`，自动跳过当前 `optimizer.step()` 并计数上报。
   * 学习率调度器 `LambdaLR` 按外层 `learn_call_count` 步进，确保多 epoch 复用不会把学习率衰减速度意外加快 $K$ 倍。

---

## 4. 奖励塑形与监控健康区间

### 奖励结构要点（`agent_ppo/feature/reward_process.py`、`conf.py`）
* **零和主目标**：`tower_hp_point`（权重 `4.0`，敌塔掉血受点塔动作/自身血量/是否 `overextend` 门控；己塔受损全额计入）、`hp_point`（权重 `1.5`）。
* **稀疏战斗与生存**：`kill_hero (+1.0)`、`death_hero (-2.5)`、`cake_partial (+0.8, ≤4次/局)`、`regen_skill (+0.5, ≤6次/局)`、`recall_success (+1.5, ≤3次/局)`。
* **每帧塑形与情境衰减**：`forward`、`attack_tower`、`defend_tower`、`overextend`、`wall_proximity`；当英雄处于敌塔射程且非点塔或低血过度深入时，`money / exp / last_hit / forward` 统一乘以 `FARM_DECAY_FACTOR = 0.25`。
* **终局奖惩**：`train_workflow.py` 在对局正常结束（`terminated`）时向最后一帧注入胜负奖励（当前 workflow 实现为 `±5.0`；`GameConfig` 中保留 `WIN_REWARD = 20.0 / LOSE_REWARD = -20.0` 预算常量供按局长度调整）。

### 28 项监控面板健康区间（`agent_ppo/conf/monitor_builder.py`）

| 指标 | 建议健康区间 | 异常信号与排查方向 |
| --- | --- | --- |
| `approx_kl` | `0.005 ~ 0.025` | 持续 `> 0.03` 频繁触发早停 → 调低 `lr` 或将 `PPO_EPOCHS` 降至 `1` |
| `clip_fraction` | `0.10 ~ 0.30` | `< 0.05` 更新过慢；`> 0.50` 步长过大 |
| `grad_norm` | `0.5 ~ 5.0` | 长期顶住 `GRAD_CLIP_RANGE = 0.5` 上限 → 检查 `lr` 或奖励尺度 |
| `value_loss` | 平滑下降 | 突然尖峰 → 检查某奖励子项是否出现极端值 |
| `policy_loss` | `-0.1 ~ 0.1` 小幅波动 | 单调上升 → 策略退化或样本分布污染 |
| `ppo_epochs_executed` | 接近 `2` | 长期 `< 2` → KL 早停触发过频 |
| `v8_nonfinite_skips_total` | `0` | 持续增长 → 检查样本脏数据、AMP 溢出或奖励异常 |

#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

V8 PPO learner 训练封装 (基于队友 Phase 2, 增加 K_epochs × mini-batch + AMP)。

队友版的设计 (V8 完全保留):
  - data_list 按 Config.data_shapes split, [batch, cut_points[i]] 二维
  - model.forward_sequence(seri_vec_full, lstm_cell, lstm_hidden) 一次处理整 batch 的 16 步
  - model.compute_loss(data_list, rst_list) 返回 [total_loss, [v,p,e], approx_kl, clip_fraction]
  - sample 协议带显式 v_old (DATA_SPLIT_SHAPE[22]), 不需要外层缓存
  - NaN 兜底 + advantage 归一化

V8 新增 (不改 sample 协议 / 不改 model 接口):
  - PPO_EPOCHS × NUM_MINI_BATCHES: 单 batch 重复 K_epochs 次, 每个 epoch 内 shuffle 切 mini-batch;
    沿 batch 维切片不破坏 LSTM 16 步时序连贯性。
  - KL 早停: epoch 末 mean(|approx_kl|) > TARGET_KL × KL_STOP_FACTOR 立即终止剩余 epochs。
  - AMP autocast + GradScaler: GPU 上 fp16 训练, 吞吐 +30%~80%, 显存 -50%。
  - pinned memory + non_blocking H2D: 数据搬运与 compute 重叠。
  - 梯度健康检查: unscale 后 grad_norm 非有限则跳过 step (scaler 自己降级 scale)。
  - 动态 mini-batch 数: 按 batch_size 决定切几份, 小 batch 不会切到空。
  - scheduler 节奏修正: 按 learn() 外层调用次数衰减, 与队友 K=1 节奏等价
    (内部 K_epochs × mini-batch 多步更新, 但 lr 不会被加快 K 倍)。

设计要点:
  - advantage 归一化仍在外层做一次 (基于完整 batch 统计), 不像队友是 split 后立即做;
    每个 mini-batch 共享同一组归一化基准, 防小 mini-batch 内统计噪声。
  - v_old 字段已在 sample 里, mini-batch 切片时自然带上, model.compute_loss 内部读取即可,
    无需外层缓存。
"""

import os
import time

import torch

from agent_ppo.conf.conf import Config


def normalize_advantage_with_mask(advantage: torch.Tensor, mask: torch.Tensor,
                                  eps: float = 1e-5) -> torch.Tensor:
    """Batch-level advantage normalization with is_train mask.

    Dead frames (mask=0) do not participate in mean/std. All-zero mask returns zeros.
    """
    if mask.sum() < 1e-3:
        return torch.zeros_like(advantage)
    masked = advantage * mask
    mean = masked.sum() / mask.sum()
    var = ((advantage - mean) ** 2 * mask).sum() / mask.sum()
    std = torch.sqrt(var + eps)
    return (advantage - mean) / std


class Algorithm:
    """V8 PPO learner: K_epochs × mini-batch + AMP + KL 早停 + 队友的 NaN 兜底。"""

    def __init__(self, model, optimizer, scheduler, device=None, logger=None, monitor=None):
        self.device = device
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.parameters = [p for param_group in self.optimizer.param_groups for p in param_group["params"]]

        # train_step: 实际 optimizer.step 次数 (mini-batch 粒度);
        # learn_call_count: 外层 learn() 调用次数, 用于驱动 scheduler 衰减 (与队友 K=1 节奏一致)。
        self.train_step = 0
        self.learn_call_count = 0

        self.logger = logger
        self.monitor = monitor

        self.cut_points = [value[0] for value in Config.data_shapes]
        self.data_split_shape = Config.DATA_SPLIT_SHAPE
        self.seri_vec_split_shape = Config.SERI_VEC_SPLIT_SHAPE
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE

        # V8 超参 (全部从 Config 读, 缺省回退队友默认行为)
        self.ppo_epochs = getattr(Config, "PPO_EPOCHS", 1)
        self.num_mini_batches_target = getattr(Config, "NUM_MINI_BATCHES_TARGET", 1)
        self.min_mb_size = getattr(Config, "MIN_MB_SIZE", 32)
        self.target_kl = getattr(Config, "TARGET_KL", 0.02)
        self.kl_stop_factor = getattr(Config, "KL_STOP_FACTOR", 1.5)
        self.skip_nonfinite_loss = getattr(Config, "SKIP_NONFINITE_LOSS", True)
        self.skip_nonfinite_grad = getattr(Config, "SKIP_NONFINITE_GRAD", True)

        self.use_pinned_memory = (
            getattr(Config, "USE_PINNED_MEMORY", True)
            and isinstance(self.device, torch.device)
            and self.device.type == "cuda"
        )
        self.use_amp = (
            getattr(Config, "USE_AMP", True)
            and isinstance(self.device, torch.device)
            and self.device.type == "cuda"
        )
        # 新旧两套 AMP API 兼容: torch.amp (>=2.0) / torch.cuda.amp (<2.0)
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            try:
                self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
                self._autocast_ctx = lambda: torch.amp.autocast("cuda", enabled=self.use_amp)
            except (TypeError, AttributeError):
                self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
                self._autocast_ctx = lambda: torch.cuda.amp.autocast(enabled=self.use_amp)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
            self._autocast_ctx = lambda: torch.cuda.amp.autocast(enabled=self.use_amp)

        # 累计计数器, 监控时一并上报
        self._nonfinite_skip_count = 0

        self.last_report_monitor_time = 0

    # -------------------------------------------------------------------- #
    # 内部辅助: 在 mini-batch 上跑一次 forward + compute_loss               #
    # -------------------------------------------------------------------- #
    def _forward_loss_on_mb(self, data_list_2d, mb_idx, batch_size_full):
        """在 batch 维做 index_select 取 mini-batch, 走 model.forward_sequence + compute_loss。

        返回 (total_loss, info_list) 与队友 K=1 的 compute_loss 输出完全一致, 方便复用监控逻辑。
        """
        # 沿 batch 维切片 (mini-batch 不破坏每条 sample 内 16 步的 LSTM 序列)
        mb_data_2d = [d.index_select(0, mb_idx) for d in data_list_2d]
        # compute_loss 内部按 Config.data_shapes 顺序 reshape(-1), 所以 mb_data_2d 仍是 [mb, cut_points[i]];
        # 这里直接 reshape(-1) 与队友的处理方式保持一致
        mb_data_list = [d.reshape(-1) for d in mb_data_2d]

        mb_size = mb_idx.numel()
        seri_vec_full = mb_data_list[0].reshape(mb_size, Config.data_shapes[0][0])
        lstm_cell_state = mb_data_list[-2].reshape(mb_size, self.lstm_unit_size)
        lstm_hidden_state = mb_data_list[-1].reshape(mb_size, self.lstm_unit_size)

        rst_list = self.model.forward_sequence(
            seri_vec_full, lstm_cell_state, lstm_hidden_state, inference=False
        )
        total_loss, info_list = self.model.compute_loss(mb_data_list, rst_list)
        return total_loss, info_list

    # -------------------------------------------------------------------- #
    # 主入口: learn()                                                       #
    # -------------------------------------------------------------------- #
    def learn(self, list_sample_data):
        """V8 训练入口: K_epochs × mini-batch + AMP + KL 早停。"""
        # ---------- 1. 拼 batch (pinned + non_blocking 让 H2D 与 compute 重叠) ----------
        sample_tensors = [torch.as_tensor(s.sample, dtype=torch.float32) for s in list_sample_data]
        cpu_batch = torch.stack(sample_tensors)
        if self.use_pinned_memory and not cpu_batch.is_pinned():
            try:
                cpu_batch = cpu_batch.pin_memory()
            except RuntimeError:
                # 某些环境不支持 pin (如 CPU 内存不足), 静默回退
                pass
        _input_datas = cpu_batch.to(self.device, non_blocking=True)
        batch_size = _input_datas.shape[0]

        results = {}

        # 维度自检, 与队友 K=1 一致, 出错时 fail-fast (而不是悄悄读错字段)
        if _input_datas.shape[1] != Config.SAMPLE_DIM:
            msg = (
                f"Sample dim mismatch: got {_input_datas.shape[1]}, "
                f"expected {Config.SAMPLE_DIM}. "
                "Clear replay buffer and restart actor/learner after protocol changes."
            )
            if self.logger:
                self.logger.error(msg)
            raise ValueError(msg)

        # ---------- 2. split 字段 (保留 [batch, cut_points[i]] 二维, mini-batch 切片用) ----------
        data_list_2d = list(_input_datas.split(self.cut_points, dim=1))

        # ---------- 3. 外层一次性 advantage 归一化 (基于完整 batch 统计) ----------
        # 队友 K=1 时 split 完立刻 reshape(-1) 再归一化, 这里我们保留 [batch, T] 形态;
        # 归一化逻辑等价, 但用整 batch 而不是每 mini-batch 各自归, 避免小 mini 内统计噪声。
        advantage_idx = 2
        is_train_idx = Config.SAMPLE_FIELD_IS_TRAIN_IDX
        adv_raw_full = data_list_2d[advantage_idx].reshape(-1)
        is_train_full = data_list_2d[is_train_idx].reshape(-1)
        adv_norm_full = normalize_advantage_with_mask(adv_raw_full, is_train_full)
        # 写回 2D 形态, mini-batch 切片自然带上归一化后的值
        data_list_2d[advantage_idx] = adv_norm_full.reshape(data_list_2d[advantage_idx].shape)

        # ---------- 4. Stage-1 debug 日志 (与队友一致, 仅 1/5 步打) ----------
        from agent_ppo.debug.stage1_debug import log_seri_vec_sample_stats
        if batch_size > 0:
            log_seri_vec_sample_stats(
                data_list_2d[0][0, : Config.DATA_SPLIT_SHAPE[0]].detach().cpu().numpy(),
                self.logger,
                self.train_step + 1,
                only_steps=(1, 5),
            )

        # ---------- 5. K_epochs × mini-batch 训练循环 ----------
        self.model.set_train_mode()

        # 动态 mini-batch 数: 小 batch 不能切到空
        num_mb = max(1, min(self.num_mini_batches_target, max(1, batch_size // self.min_mb_size)))
        num_mb = min(num_mb, batch_size)
        mb_size = max(1, batch_size // num_mb)

        kl_running_sum = 0.0
        kl_running_cnt = 0
        early_stopped_at = None
        last_total_loss = None
        last_info_list = None
        last_grad_norm = torch.tensor(0.0, device=self.device)
        skipped_this_call = 0

        for epoch_idx in range(self.ppo_epochs):
            perm = torch.randperm(batch_size, device=self.device)
            epoch_kl_sum = 0.0
            epoch_kl_cnt = 0

            for mb_start in range(0, batch_size, mb_size):
                mb_idx = perm[mb_start: mb_start + mb_size]
                if mb_idx.numel() == 0:
                    continue

                self.optimizer.zero_grad(set_to_none=True)
                with self._autocast_ctx():
                    total_loss, info_list = self._forward_loss_on_mb(
                        data_list_2d, mb_idx, batch_size
                    )

                # NaN/Inf 兜底 (队友 K=1 时是直接 return; 我们这里跳过本 mini-batch 但继续后面的)
                if self.skip_nonfinite_loss and not torch.isfinite(total_loss):
                    if self.logger:
                        self.logger.warning(
                            f"[V8] non-finite total_loss at train_step={self.train_step}, "
                            f"epoch={epoch_idx}, mb_start={mb_start}; skip mini-batch"
                        )
                    if self.monitor:
                        # 上报 nan 标记, 让面板能直接看到失稳事件
                        self.monitor.put_data({os.getpid(): {k: "nan" for k in (
                            "total_loss", "value_loss", "policy_loss", "entropy_loss"
                        )}})
                    self._nonfinite_skip_count += 1
                    skipped_this_call += 1
                    self.train_step += 1
                    continue

                # backward + grad clip + step (走 GradScaler)
                self.scaler.scale(total_loss).backward()

                grad_norm = torch.tensor(0.0, device=self.device)
                if Config.USE_GRAD_CLIP:
                    # 必须 unscale 后才能 clip_grad_norm
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.parameters, Config.GRAD_CLIP_RANGE
                    )

                    # 梯度健康检查: 非有限就跳过 step (scaler 自动降级 loss scale)
                    if self.skip_nonfinite_grad and not torch.isfinite(grad_norm):
                        if self.logger:
                            self.logger.warning(
                                f"[V8] non-finite grad_norm at train_step={self.train_step}; "
                                f"skip step (scaler will downscale)"
                            )
                        self.scaler.update()
                        self._nonfinite_skip_count += 1
                        skipped_this_call += 1
                        self.train_step += 1
                        continue

                self.scaler.step(self.optimizer)
                self.scaler.update()

                self.train_step += 1
                last_total_loss = total_loss
                last_info_list = info_list
                last_grad_norm = grad_norm

                # 累计本 epoch 的 |approx_kl| (V3/队友的 approx_kl 是 k1 估计可正可负, 用绝对值)
                _, loss_items, approx_kl_t, _clip_t = info_list[0], info_list[1], info_list[2], info_list[3]
                kl_value = float(approx_kl_t.detach().item())
                epoch_kl_sum += abs(kl_value)
                epoch_kl_cnt += 1

            # ---------- 6. epoch 末 KL 早停 ----------
            if epoch_kl_cnt > 0:
                epoch_kl_mean = epoch_kl_sum / epoch_kl_cnt
                kl_running_sum += epoch_kl_sum
                kl_running_cnt += epoch_kl_cnt
                if epoch_kl_mean > self.target_kl * self.kl_stop_factor:
                    early_stopped_at = epoch_idx + 1
                    break

        # ---------- 7. scheduler 按外层 learn() 调用次数衰减 (与队友 K=1 节奏一致) ----------
        self.learn_call_count += 1
        # 直接同步 last_epoch + step(), 避开 PyTorch deprecation warning
        self.scheduler.last_epoch = self.learn_call_count - 1
        self.scheduler.step()

        # ---------- 8. 整理 results (基于最后一次成功的 mini-batch) ----------
        if last_total_loss is not None:
            results["total_loss"] = round(float(last_total_loss.item()), 4)

        # V8 batch 级新指标
        results["ppo_epochs_executed"] = (
            early_stopped_at if early_stopped_at is not None else self.ppo_epochs
        )
        results["ppo_early_stopped"] = 1 if early_stopped_at is not None else 0
        results["v8_num_mini_batches"] = num_mb
        results["v8_mb_size"] = mb_size
        results["v8_nonfinite_skips_total"] = self._nonfinite_skip_count
        if kl_running_cnt > 0:
            results["kl_running_mean"] = round(kl_running_sum / kl_running_cnt, 5)

        # ---------- 9. 60s 节流监控上报 (与队友一致, 加 V8 新指标) ----------
        now = time.time()
        if now - self.last_report_monitor_time >= 60 and last_info_list is not None:
            _, loss_breakdown, approx_kl_val, clip_fraction_val = last_info_list
            results["value_loss"] = round(float(loss_breakdown[0].item()), 4)
            results["policy_loss"] = round(float(loss_breakdown[1].item()), 4)
            results["entropy_loss"] = round(float(loss_breakdown[2].item()), 4)
            results["approx_kl"] = round(float(approx_kl_val.item()), 5)
            results["clip_fraction"] = round(float(clip_fraction_val.item()), 4)
            results["grad_norm"] = round(float(last_grad_norm.item()), 4)
            results["lr"] = round(float(self.optimizer.param_groups[0]["lr"]), 6)
            train_mask = is_train_full > 0.5
            if train_mask.sum() > 0:
                valid_adv = adv_norm_full[train_mask]
                results["advantage_mean"] = round(float(valid_adv.mean().item()), 4)
                results["advantage_std"] = round(float(valid_adv.std(unbiased=False).item()), 4)
            if self.monitor:
                self.monitor.put_data({os.getpid(): results})
            self.last_report_monitor_time = now

        # ---------- 10. stage1 debug 文本日志 (与队友一致) ----------
        if last_info_list is not None:
            from agent_ppo.debug.stage1_debug import log_ppo_step_metrics
            _, _, approx_kl_val, clip_fraction_val = last_info_list
            adv_mean = 0.0
            adv_std = 0.0
            train_mask = is_train_full > 0.5
            if train_mask.sum() > 0:
                valid_adv = adv_norm_full[train_mask]
                adv_mean = float(valid_adv.mean().item())
                adv_std = float(valid_adv.std(unbiased=False).item())
            log_ppo_step_metrics(
                self.logger,
                self.train_step,
                float(approx_kl_val.item()),
                float(clip_fraction_val.item()),
                adv_mean,
                adv_std,
                float(last_total_loss.item()) if last_total_loss is not None else 0.0,
                every=1,
            )

        return results

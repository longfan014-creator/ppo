#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Stage 1 联调 debug（默认关闭）.

仅当环境变量 STAGE1_DEBUG=1（或 true/yes）时输出；写入 logger。
train_test 且需终端可见时，可同样设置 STAGE1_DEBUG=1（会额外 print）。
"""
import os
from typing import Dict, Optional

import numpy as np

from agent_ppo.conf.conf import Config


def _is_train_test_mode() -> bool:
    return os.environ.get("is_train_test", "False").lower() == "true"


def is_enabled() -> bool:
    return os.environ.get("STAGE1_DEBUG", "").strip() in ("1", "true", "True", "yes")


def _emit(message: str, logger) -> None:
    """train_test 时同时 print，保证终端能看到 aisrv 侧 debug。"""
    if logger is not None:
        logger.info(message)
    if _is_train_test_mode():
        print(message, flush=True)


def _sample_every(default: int) -> int:
    return 50 if _is_train_test_mode() else default


def log_feature_dict_stats(
    feature_dict: Dict[str, np.ndarray],
    logger,
    episode_cnt: int,
    frame_no: int,
    sample_every: int = 200,
):
    """抽样打印 entity raw 的 min/max/mean（用于校准 ini min_max）。"""
    if not is_enabled():
        return
    sample_every = _sample_every(sample_every)
    if frame_no % sample_every != 0 and frame_no != 0:
        return
    parts = [f"[STAGE1_DEBUG] feature_stats ep={episode_cnt} frame={frame_no}"]
    for name in Config.ENTITY_SLOTS:
        raw = feature_dict.get(f"{name}_raw")
        mask = feature_dict.get(f"{name}_mask")
        if raw is None:
            continue
        alive = float(mask.sum()) if mask is not None else float("nan")
        parts.append(
            f"  {name}: alive_slots={alive:.0f} "
            f"raw_min={float(raw.min()):.4f} raw_max={float(raw.max()):.4f} "
            f"raw_mean={float(raw.mean()):.4f}"
        )
    g = feature_dict.get("global_raw")
    if g is not None:
        parts.append(
            f"  global: min={float(g.min()):.4f} max={float(g.max()):.4f} "
            f"wall=[{float(g[5]):.3f},{float(g[6]):.3f},{float(g[7]):.3f},{float(g[8]):.3f}]"
        )
    _emit("\n".join(parts), logger)


def log_episode_walk_metrics(
    logger,
    episode_cnt: int,
    frame_no: int,
    reward_sum: float,
    truncated: bool,
    eval_mode: bool,
    z_samples: list,
    wall_proximity_count: int,
    total_frame_count: int,
):
    """每局结束打印贴墙监控（不依赖 60s monitor 周期）。"""
    if not is_enabled():
        return
    if eval_mode:
        return
    hero_z_std = float(np.std(z_samples)) if z_samples else 0.0
    hero_z_mean = float(np.mean(z_samples)) if z_samples else 0.0
    wall_ratio = (
        wall_proximity_count / float(total_frame_count) if total_frame_count > 0 else 0.0
    )
    _emit(
        f"[STAGE1_DEBUG] episode_end ep={episode_cnt} frame={frame_no} "
        f"truncated={truncated} reward_sum={reward_sum:.3f} "
        f"hero_z_mean={hero_z_mean:.1f} hero_z_std={hero_z_std:.1f} "
        f"wall_proximity_ratio={wall_ratio:.4f} "
        f"(healthy: z_std in [3000,8000], wall_ratio < 0.15)",
        logger,
    )


def log_ppo_step_metrics(
    logger,
    train_step: int,
    approx_kl: float,
    clip_fraction: float,
    advantage_mean: float,
    advantage_std: float,
    total_loss: float,
    every: int = 1,
):
    """learner 每步 PPO 指标（train_test 小 batch 时建议 every=1）。"""
    if not is_enabled():
        return
    if train_step % every != 0:
        return
    _emit(
        f"[STAGE1_DEBUG] learn step={train_step} "
        f"approx_kl={approx_kl:.5f} clip_fraction={clip_fraction:.4f} "
        f"adv_mean={advantage_mean:.4f} adv_std={advantage_std:.4f} "
        f"total_loss={total_loss:.4f} "
        f"(healthy: kl<0.1, clip in [0.1,0.5])",
        logger,
    )


def log_seri_vec_sample_stats(seri_vec, logger, train_step: int, only_steps=(1,)):
    """从 learner 收到的 seri_vec 反查特征统计（train_test 终端常只有 learner 输出）。"""
    if not is_enabled() or not _is_train_test_mode():
        return
    if train_step not in only_steps:
        return
    vec = np.asarray(seri_vec, dtype=np.float64).reshape(-1)
    if vec.size < Config.DATA_SPLIT_SHAPE[0]:
        return
    feat = vec[: Config.DATA_SPLIT_SHAPE[0]]
    lines = [
        f"[STAGE1_DEBUG] sample_seri_vec_stats train_step={train_step} "
        f"seri_vec_len={vec.size}"
    ]
    offset = 0
    for name, slots in Config.ENTITY_SLOTS.items():
        raw_dim = Config.ENTITY_RAW_DIMS[name]
        raw_size = slots * raw_dim
        raw_part = feat[offset : offset + raw_size]
        offset += raw_size
        mask_part = feat[offset : offset + slots]
        offset += slots
        lines.append(
            f"  {name}: mask_sum={float(mask_part.sum()):.0f} "
            f"raw_min={float(raw_part.min()):.4f} raw_max={float(raw_part.max()):.4f}"
        )
    if offset + Config.GLOBAL_RAW_DIM <= feat.size:
        g = feat[offset : offset + Config.GLOBAL_RAW_DIM]
        lines.append(
            f"  global: wall=[{float(g[5]):.3f},{float(g[6]):.3f},"
            f"{float(g[7]):.3f},{float(g[8]):.3f}]"
        )
    _emit("\n".join(lines), logger)


def log_soldier_slot_hint(
    logger,
    episode_cnt: int,
    frame_no: int,
    soldier_process,
    frame_state: dict,
    sample_every: int = 500,
):
    """打印 SoldierProcess 排序前 4 个 runtime_id，供与 env target slot 人工对照。"""
    if not is_enabled():
        return
    sample_every = _sample_every(sample_every)
    if frame_no % sample_every != 0 and frame_no != 0:
        return
    ids = getattr(soldier_process, "_last_sorted_runtime_ids", None)
    if not ids:
        return
    top4 = list(ids[:4])
    _emit(
        f"[STAGE1_DEBUG] soldier_top4 ep={episode_cnt} frame={frame_no} "
        f"runtime_ids={top4} (compare with env legal_action target slots 3-6)",
        logger,
    )

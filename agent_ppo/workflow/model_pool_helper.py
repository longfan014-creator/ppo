#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""List model.ckpt-{id}.pkl in pool path and pick lagged checkpoint id."""
import glob
import os
import random
import re

_CKPT_RE = re.compile(r"model\.ckpt-(\d+)\.pkl$")


def list_checkpoint_ids(model_dir):
    if not model_dir or not os.path.isdir(model_dir):
        return []
    ids = []
    for path in glob.glob(os.path.join(model_dir, "model.ckpt-*.pkl")):
        m = _CKPT_RE.search(os.path.basename(path))
        if m:
            ids.append(int(m.group(1)))
    return sorted(set(ids))


def pick_lagged_model_id(model_dir, lag_steps=(1, 2, 3), min_ckpts=2):
    """Return checkpoint id string for opponent, or 'latest' if pool too small."""
    ids = list_checkpoint_ids(model_dir)
    if len(ids) < min_ckpts:
        return "latest"
    latest = ids[-1]
    lag = random.choice(lag_steps)
    idx = max(0, len(ids) - 1 - lag)
    chosen = ids[idx]
    if chosen == latest and len(ids) >= 2:
        chosen = ids[-2]
    return str(chosen)

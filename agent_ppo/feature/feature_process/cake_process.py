#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""CakeProcess - 神符特征.

Slot 0 = 我方侧神符 (按 main_camp 视角的 main 位置)
Slot 1 = 敌方侧神符 (按 main_camp 视角的 enemy 位置)

输出 6 维 per slot. 见 spec 3.2.5 + 附录 A CAKE_LOCATIONS_BY_CAMP.
"""
import configparser
import math
import os

import numpy as np

from agent_ppo.conf.conf import Config
from agent_ppo.feature.feature_process.feature_normalizer import FeatureNormalizer

# 神符固定位置 (原始坐标, 不镜像).
# 蓝方阵营视角: main 位置在自己塔附近, enemy 位置在敌方塔附近.
CAKE_LOCATIONS_BY_CAMP = {
    1: {"main": (-15220, -15120), "enemy": (15340, 15100)},
    2: {"main": (15340, 15100), "enemy": (-15220, -15120)},
}

# 判定神符"匹配"该 slot 的距离阈值
MATCH_RADIUS = 2000


class CakeProcess:
    def __init__(self, main_camp: int, main_hero_player_id: int):
        self.main_camp = main_camp
        self.main_hero_player_id = main_hero_player_id
        # 红方坐标镜像 (= camp 2)
        self.transform_camp2_to_camp1 = (main_camp == 2)
        self.normalizer = FeatureNormalizer()
        self._load_config()
        # 该阵营视角下两个 slot 的目标位置 (原始坐标)
        camp_key = main_camp
        if camp_key not in CAKE_LOCATIONS_BY_CAMP:
            # 兜底, 不应出现
            camp_key = 1
        locs = CAKE_LOCATIONS_BY_CAMP[camp_key]
        self.slot_targets = [locs["main"], locs["enemy"]]

    def _load_config(self):
        config = configparser.ConfigParser()
        config.optionxform = str
        cfg_path = os.path.join(os.path.dirname(__file__), "cake_feature_config.ini")
        config.read(cfg_path)
        feature_norm_strs = [f"{k}:{v}" for k, v in config["feature_config"].items()]
        self.map_feature_to_norm = self.normalizer.parse_config(feature_norm_strs)
        self.feature_order = list(config["feature_functions"].keys())
        self.feature_funcs = {
            name: getattr(self, func_name)
            for name, func_name in config["feature_functions"].items()
        }

    def process(self, frame_state):
        raw = np.zeros(
            (Config.ENTITY_SLOTS["cake"], Config.ENTITY_RAW_DIMS["cake"]),
            dtype=np.float32,
        )
        mask = np.zeros(Config.ENTITY_SLOTS["cake"], dtype=np.float32)

        # 定位我方英雄 (供 relative / distance 计算)
        self._main_hero = None
        for hero in frame_state.get("hero_states", []):
            if hero.get("runtime_id") == self.main_hero_player_id:
                self._main_hero = hero
                break

        cakes = frame_state.get("cakes", []) or []
        # 给每个 slot 匹配最近的 cake (在 MATCH_RADIUS 内)
        for slot_idx, (tx, tz) in enumerate(self.slot_targets):
            best = None
            best_d = float("inf")
            for cake in cakes:
                loc = cake.get("collider", {}).get("location", {})
                cx = loc.get("x", 0)
                cz = loc.get("z", 0)
                d = math.hypot(cx - tx, cz - tz)
                if d < MATCH_RADIUS and d < best_d:
                    best_d = d
                    best = cake
            if best is not None:
                mask[slot_idx] = 1.0
                self._current_cake = best
                self._current_slot_target = (tx, tz)
                for f_idx, name in enumerate(self.feature_order):
                    value = self.feature_funcs[name]()
                    norm_func, *params = self.map_feature_to_norm[name]
                    raw[slot_idx, f_idx] = float(norm_func(value, *params))
            # padded slot: raw 全 0, mask=0 (已默认)
        return raw, mask

    # ---- per-slot 临时状态 ----
    _current_cake = None
    _current_slot_target = (0, 0)

    def _hero_xz(self):
        if not self._main_hero:
            return 0, 0
        loc = self._main_hero.get("location", {})
        return loc.get("x", 0), loc.get("z", 0)

    def _cake_xz(self):
        loc = self._current_cake.get("collider", {}).get("location", {})
        return loc.get("x", 0), loc.get("z", 0)

    def _mirror_x(self, x):
        if self.transform_camp2_to_camp1 and x != 100000:
            return -x
        return x

    def _mirror_z(self, z):
        if self.transform_camp2_to_camp1 and z != 100000:
            return -z
        return z

    def get_exists(self):
        return 1.0

    def get_location_x(self):
        cx, _ = self._cake_xz()
        return self._mirror_x(cx)

    def get_location_z(self):
        _, cz = self._cake_xz()
        return self._mirror_z(cz)

    def get_relative_x(self):
        hx, _ = self._hero_xz()
        cx, _ = self._cake_xz()
        return self._mirror_x(cx - hx)

    def get_relative_z(self):
        _, hz = self._hero_xz()
        _, cz = self._cake_xz()
        return self._mirror_z(cz - hz)

    def get_distance(self):
        hx, hz = self._hero_xz()
        cx, cz = self._cake_xz()
        return math.hypot(cx - hx, cz - hz)

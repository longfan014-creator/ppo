#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""GlobalProcess - 提取不属于任何 entity 的全局特征."""
import configparser
import math
import os

import numpy as np

from agent_ppo.conf.conf import Config
from agent_ppo.feature.feature_process.feature_normalizer import FeatureNormalizer

LATE_GAME_FRAME_THRESHOLD = 6000
TOTAL_FRAME_MAX = 20000


class GlobalProcess:
    """Stage 1 global feature extractor."""

    def __init__(self, main_camp: int, main_hero_player_id: int):
        self.main_camp = main_camp
        self.main_hero_player_id = main_hero_player_id
        self.normalizer = FeatureNormalizer()
        self._load_config()
        self._main_hero = None
        self._enemy_outer_tower = None
        self._frame_no = 0

    def _load_config(self):
        config = configparser.ConfigParser()
        config.optionxform = str
        cfg_path = os.path.join(os.path.dirname(__file__), "global_feature_config.ini")
        config.read(cfg_path)
        feature_norm_strs = [f"{k}:{v}" for k, v in config["feature_config"].items()]
        self.map_feature_to_norm = self.normalizer.parse_config(feature_norm_strs)
        self.feature_order = list(config["feature_functions"].keys())
        self.feature_funcs = {
            name: getattr(self, func_name)
            for name, func_name in config["feature_functions"].items()
        }

    def process(self, frame_state, observation_legal_action=None) -> np.ndarray:
        """Returns shape (GLOBAL_RAW_DIM,) float32."""
        self._main_hero = None
        for hero in frame_state.get("hero_states", []):
            if hero.get("runtime_id") == self.main_hero_player_id:
                self._main_hero = hero
                break

        self._frame_no = frame_state.get("frame_no", 0)
        enemy_camp = 2 if self.main_camp == 1 else 1
        for npc in frame_state.get("npc_states", []):
            if npc.get("camp") == enemy_camp and npc.get("sub_type") == 21:
                self._enemy_outer_tower = npc
                break

        raw = np.zeros(Config.GLOBAL_RAW_DIM, dtype=np.float32)
        for i, name in enumerate(self.feature_order):
            value = self.feature_funcs[name]()
            norm_func, *params = self.map_feature_to_norm[name]
            raw[i] = float(norm_func(value, *params))
        return raw

    def get_frame_progress(self):
        return min(1.0, self._frame_no / float(TOTAL_FRAME_MAX))

    def get_main_camp_is_blue(self):
        return 1.0 if self.main_camp == 1 else 0.0

    def _get_summoner_slot(self):
        if not self._main_hero:
            return None
        slots = self._main_hero.get("skill_state", {}).get("slot_states", [])
        for slot in slots:
            if slot.get("slot_type") == 4:
                return slot
        return None

    def get_summoner_usable(self):
        slot = self._get_summoner_slot()
        if not slot:
            return 0.0
        return 1.0 if slot.get("usable") else 0.0

    def get_summoner_cd(self):
        slot = self._get_summoner_slot()
        if not slot:
            return 0.0
        cd_max = slot.get("cooldown_max", 0)
        if cd_max <= 0:
            return 0.0
        return min(1.0, slot.get("cooldown", 0) / float(cd_max))

    def get_is_late_game(self):
        return 1.0 if self._frame_no >= LATE_GAME_FRAME_THRESHOLD else 0.0

    def _hero_x(self):
        if not self._main_hero:
            return 0
        return self._main_hero.get("location", {}).get("x", 0)

    def _hero_z(self):
        if not self._main_hero:
            return 0
        return self._main_hero.get("location", {}).get("z", 0)

    def get_wall_x_pos(self):
        x = self._hero_x()
        return max(0.0, min(1.0, (Config.MAP_HALF - x) / float(Config.MAP_HALF)))

    def get_wall_x_neg(self):
        x = self._hero_x()
        return max(0.0, min(1.0, (Config.MAP_HALF + x) / float(Config.MAP_HALF)))

    def get_wall_z_pos(self):
        z = self._hero_z()
        return max(0.0, min(1.0, (Config.MAP_HALF - z) / float(Config.MAP_HALF)))

    def get_wall_z_neg(self):
        z = self._hero_z()
        return max(0.0, min(1.0, (Config.MAP_HALF + z) / float(Config.MAP_HALF)))

    def get_in_enemy_outer_tower_range(self):
        """我方英雄是否在敌外塔攻击范围内（拆塔/抗塔）。"""
        if not self._main_hero or not self._enemy_outer_tower:
            return 0.0
        if self._enemy_outer_tower.get("hp", 0) <= 0:
            return 0.0
        hx = self._hero_x()
        hz = self._hero_z()
        loc = self._enemy_outer_tower.get("location", {})
        ox, oz = loc.get("x", 0), loc.get("z", 0)
        dist = math.hypot(hx - ox, hz - oz)
        atk_range = self._enemy_outer_tower.get("attack_range", 0)
        if atk_range <= 0:
            return 0.0
        return 1.0 if dist <= atk_range else 0.0

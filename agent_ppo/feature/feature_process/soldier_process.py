#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""SoldierProcess - 按距我方英雄距离升序排序, 取前 10."""
import configparser
import math
import os

import numpy as np

from agent_ppo.conf.conf import Config
from agent_ppo.feature.feature_process.feature_normalizer import FeatureNormalizer

SUB_TYPE_LANE_SOLDIER = 11


class SoldierProcess:
    def __init__(self, main_camp: int, main_hero_player_id: int):
        self.main_camp = main_camp
        self.main_hero_player_id = main_hero_player_id
        self.transform_camp2_to_camp1 = main_camp == 2
        self.normalizer = FeatureNormalizer()
        self._load_config()
        self._main_tower_runtime_ids = set()
        self._last_sorted_runtime_ids = []

    def _load_config(self):
        config = configparser.ConfigParser()
        config.optionxform = str
        cfg_path = os.path.join(os.path.dirname(__file__), "soldier_feature_config.ini")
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
            (Config.ENTITY_SLOTS["soldier"], Config.ENTITY_RAW_DIMS["soldier"]),
            dtype=np.float32,
        )
        mask = np.zeros(Config.ENTITY_SLOTS["soldier"], dtype=np.float32)

        self._my_hero = None
        for hero in frame_state.get("hero_states", []):
            if hero.get("camp") == self.main_camp:
                self._my_hero = hero
                break

        self._main_tower_runtime_ids = set()
        for npc in frame_state.get("npc_states", []):
            if npc.get("camp") == self.main_camp and npc.get("sub_type") == 21:
                self._main_tower_runtime_ids.add(npc.get("runtime_id"))

        soldiers = [
            npc
            for npc in frame_state.get("npc_states", [])
            if npc.get("sub_type") == SUB_TYPE_LANE_SOLDIER
        ]

        hx, hz = self._hero_xz()
        soldiers.sort(key=lambda s: self._dist_from_hero(s, hx, hz))
        soldiers = soldiers[: Config.ENTITY_SLOTS["soldier"]]
        self._last_sorted_runtime_ids = [s.get("runtime_id") for s in soldiers]

        for slot_idx, soldier in enumerate(soldiers):
            mask[slot_idx] = 1.0
            self._cur_soldier = soldier
            for f_idx, name in enumerate(self.feature_order):
                value = self.feature_funcs[name]()
                norm_func, *params = self.map_feature_to_norm[name]
                raw[slot_idx, f_idx] = float(norm_func(value, *params))
        return raw, mask

    def _dist_from_hero(self, npc, hx, hz):
        loc = npc.get("location", {})
        return math.hypot(loc.get("x", 0) - hx, loc.get("z", 0) - hz)

    def _hero_xz(self):
        if not self._my_hero:
            return 0, 0
        loc = self._my_hero.get("location", {})
        return loc.get("x", 0), loc.get("z", 0)

    def _soldier_xz(self):
        loc = self._cur_soldier.get("location", {})
        return loc.get("x", 0), loc.get("z", 0)

    def _main_hero_runtime_id(self):
        if self._my_hero:
            return self._my_hero.get("runtime_id", self.main_hero_player_id)
        return self.main_hero_player_id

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

    def get_camp_is_self(self):
        return 1.0 if self._cur_soldier.get("camp") == self.main_camp else 0.0

    def get_hp_rate(self):
        mh = self._cur_soldier.get("max_hp", 0)
        if mh <= 0:
            return 0.0
        return self._cur_soldier.get("hp", 0) / float(mh)

    def get_location_x(self):
        x, _ = self._soldier_xz()
        return self._mirror_x(x)

    def get_location_z(self):
        _, z = self._soldier_xz()
        return self._mirror_z(z)

    def get_relative_x(self):
        sx, _ = self._soldier_xz()
        hx, _ = self._hero_xz()
        return self._mirror_x(sx - hx)

    def get_relative_z(self):
        _, sz = self._soldier_xz()
        _, hz = self._hero_xz()
        return self._mirror_z(sz - hz)

    def get_distance(self):
        sx, sz = self._soldier_xz()
        hx, hz = self._hero_xz()
        return math.hypot(sx - hx, sz - hz)

    def get_attack_main_hero(self):
        target = self._cur_soldier.get("attack_target", 0)
        return 1.0 if target == self._main_hero_runtime_id() else 0.0

    def get_attack_main_tower(self):
        target = self._cur_soldier.get("attack_target", 0)
        return 1.0 if target in self._main_tower_runtime_ids else 0.0

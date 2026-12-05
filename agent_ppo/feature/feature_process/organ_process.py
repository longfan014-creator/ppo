#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""OrganProcess - Stage 1 entity 重写.

输出 raw [6, 13] + mask [6]. Slot 顺序 (spec 3.1):
  0 = 我方 sub_type=21 (tower)
  1 = 我方 sub_type=23 (spring_tower)
  2 = 我方 sub_type=24 (crystal)
  3 = 敌方 sub_type=21
  4 = 敌方 sub_type=23
  5 = 敌方 sub_type=24
"""
import configparser
import math
import os

import numpy as np

from agent_ppo.conf.conf import Config
from agent_ppo.feature.feature_process.feature_normalizer import FeatureNormalizer

SUB_TYPE_TOWER = 21
SUB_TYPE_SPRING = 23
SUB_TYPE_CRYSTAL = 24
SLOT_SUB_TYPES = [SUB_TYPE_TOWER, SUB_TYPE_SPRING, SUB_TYPE_CRYSTAL]


class OrganProcess:
    def __init__(self, main_camp: int, main_hero_player_id: int):
        self.main_camp = main_camp
        self.main_hero_player_id = main_hero_player_id
        self.transform_camp2_to_camp1 = main_camp == 2
        self.normalizer = FeatureNormalizer()
        self._load_config()
        self._my_hero = None
        self._cur_organ = None
        self._cur_slot_is_self = False
        self._cur_sub_type = None

    def _load_config(self):
        config = configparser.ConfigParser()
        config.optionxform = str
        cfg_path = os.path.join(os.path.dirname(__file__), "organ_feature_config.ini")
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
            (Config.ENTITY_SLOTS["tower"], Config.ENTITY_RAW_DIMS["tower"]),
            dtype=np.float32,
        )
        mask = np.zeros(Config.ENTITY_SLOTS["tower"], dtype=np.float32)

        self._my_hero = None
        for hero in frame_state.get("hero_states", []):
            if hero.get("camp") == self.main_camp:
                self._my_hero = hero
                break

        organ_index = {}
        for npc in frame_state.get("npc_states", []):
            sub = npc.get("sub_type")
            if sub in SLOT_SUB_TYPES:
                organ_index[(npc.get("camp"), sub)] = npc

        my_camp = self.main_camp
        enemy_camp = 2 if my_camp == 1 else 1
        slot_keys = [
            (my_camp, SUB_TYPE_TOWER),
            (my_camp, SUB_TYPE_SPRING),
            (my_camp, SUB_TYPE_CRYSTAL),
            (enemy_camp, SUB_TYPE_TOWER),
            (enemy_camp, SUB_TYPE_SPRING),
            (enemy_camp, SUB_TYPE_CRYSTAL),
        ]

        for slot_idx, key in enumerate(slot_keys):
            organ = organ_index.get(key)
            if organ is None:
                continue
            mask[slot_idx] = 1.0
            self._cur_organ = organ
            self._cur_slot_is_self = key[0] == my_camp
            self._cur_sub_type = key[1]
            for f_idx, name in enumerate(self.feature_order):
                value = self.feature_funcs[name]()
                norm_func, *params = self.map_feature_to_norm[name]
                raw[slot_idx, f_idx] = float(norm_func(value, *params))
        return raw, mask

    def _mirror_x(self, x):
        if self.transform_camp2_to_camp1 and x != 100000:
            return -x
        return x

    def _mirror_z(self, z):
        if self.transform_camp2_to_camp1 and z != 100000:
            return -z
        return z

    def _organ_xz(self):
        loc = self._cur_organ.get("location", {})
        return loc.get("x", 0), loc.get("z", 0)

    def _hero_xz(self):
        if not self._my_hero:
            return 0, 0
        loc = self._my_hero.get("location", {})
        return loc.get("x", 0), loc.get("z", 0)

    def get_alive(self):
        return 1.0 if self._cur_organ.get("hp", 0) > 0 else 0.0

    def get_camp_is_self(self):
        return 1.0 if self._cur_slot_is_self else 0.0

    def get_subtype_tower(self):
        return 1.0 if self._cur_sub_type == SUB_TYPE_TOWER else 0.0

    def get_subtype_spring(self):
        return 1.0 if self._cur_sub_type == SUB_TYPE_SPRING else 0.0

    def get_subtype_crystal(self):
        return 1.0 if self._cur_sub_type == SUB_TYPE_CRYSTAL else 0.0

    def get_hp_rate(self):
        mh = self._cur_organ.get("max_hp", 0)
        if mh <= 0:
            return 0.0
        return self._cur_organ.get("hp", 0) / float(mh)

    def get_location_x(self):
        x, _ = self._organ_xz()
        return self._mirror_x(x)

    def get_location_z(self):
        _, z = self._organ_xz()
        return self._mirror_z(z)

    def get_relative_x(self):
        ox, _ = self._organ_xz()
        hx, _ = self._hero_xz()
        return self._mirror_x(ox - hx)

    def get_relative_z(self):
        _, oz = self._organ_xz()
        _, hz = self._hero_xz()
        return self._mirror_z(oz - hz)

    def get_distance(self):
        ox, oz = self._organ_xz()
        hx, hz = self._hero_xz()
        return math.hypot(ox - hx, oz - hz)

    def get_attack_range(self):
        return self._cur_organ.get("attack_range", 0)

    def get_targeting_main_hero(self):
        """该塔是否正在攻击我方英雄（敌外塔仇恨看 slot 3）。"""
        if not self._my_hero:
            return 0.0
        main_rid = self._my_hero.get("runtime_id", self.main_hero_player_id)
        target = self._cur_organ.get("attack_target", 0)
        return 1.0 if target == main_rid else 0.0

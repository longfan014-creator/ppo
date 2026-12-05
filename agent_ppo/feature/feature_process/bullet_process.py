#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""BulletProcess - 所有子弹按距我方英雄距离升序, 取前 8."""
import configparser
import math
import os

import numpy as np

from agent_ppo.conf.conf import Config
from agent_ppo.feature.feature_process.feature_normalizer import FeatureNormalizer


class BulletProcess:
    def __init__(self, main_camp: int, main_hero_player_id: int):
        self.main_camp = main_camp
        self.main_hero_player_id = main_hero_player_id
        self.transform_camp2_to_camp1 = main_camp == 2
        self.normalizer = FeatureNormalizer()
        self._load_config()

    def _load_config(self):
        config = configparser.ConfigParser()
        config.optionxform = str
        cfg_path = os.path.join(os.path.dirname(__file__), "bullet_feature_config.ini")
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
            (Config.ENTITY_SLOTS["bullet"], Config.ENTITY_RAW_DIMS["bullet"]),
            dtype=np.float32,
        )
        mask = np.zeros(Config.ENTITY_SLOTS["bullet"], dtype=np.float32)

        self._my_hero = None
        self._enemy_hero_runtime_id = None
        for hero in frame_state.get("hero_states", []):
            if hero.get("runtime_id") == self.main_hero_player_id:
                self._my_hero = hero
            elif hero.get("camp") != self.main_camp:
                self._enemy_hero_runtime_id = hero.get("runtime_id")
        self._enemy_tower_runtime_ids = set()
        for npc in frame_state.get("npc_states", []):
            if npc.get("camp") != self.main_camp and npc.get("sub_type") == 21:
                self._enemy_tower_runtime_ids.add(npc.get("runtime_id"))

        bullets = frame_state.get("bullets", []) or []
        hx, hz = self._hero_xz()
        bullets = sorted(bullets, key=lambda b: self._dist(b, hx, hz))
        bullets = bullets[: Config.ENTITY_SLOTS["bullet"]]

        for slot_idx, bullet in enumerate(bullets):
            mask[slot_idx] = 1.0
            self._cur_bullet = bullet
            for f_idx, name in enumerate(self.feature_order):
                value = self.feature_funcs[name]()
                norm_func, *params = self.map_feature_to_norm[name]
                raw[slot_idx, f_idx] = float(norm_func(value, *params))
        return raw, mask

    def _dist(self, bullet, hx, hz):
        loc = bullet.get("location", {})
        return math.hypot(loc.get("x", 0) - hx, loc.get("z", 0) - hz)

    def _hero_xz(self):
        if not self._my_hero:
            return 0, 0
        loc = self._my_hero.get("location", {})
        return loc.get("x", 0), loc.get("z", 0)

    def _bullet_xz(self):
        loc = self._cur_bullet.get("location", {})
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

    def get_source_enemy_hero(self):
        return 1.0 if self._cur_bullet.get("source_actor") == self._enemy_hero_runtime_id else 0.0

    def get_source_enemy_tower(self):
        return 1.0 if self._cur_bullet.get("source_actor") in self._enemy_tower_runtime_ids else 0.0

    def get_location_x(self):
        x, _ = self._bullet_xz()
        return self._mirror_x(x)

    def get_location_z(self):
        _, z = self._bullet_xz()
        return self._mirror_z(z)

    def get_relative_x(self):
        bx, _ = self._bullet_xz()
        hx, _ = self._hero_xz()
        return self._mirror_x(bx - hx)

    def get_relative_z(self):
        _, bz = self._bullet_xz()
        _, hz = self._hero_xz()
        return self._mirror_z(bz - hz)

    def get_distance(self):
        bx, bz = self._bullet_xz()
        hx, hz = self._hero_xz()
        return math.hypot(bx - hx, bz - hz)

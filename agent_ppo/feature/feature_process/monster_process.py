#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""MonsterProcess - actor_type=1 的野怪, 河神 (config_id=6827) 优先."""
import configparser
import math
import os

import numpy as np

from agent_ppo.conf.conf import Config
from agent_ppo.feature.feature_process.feature_normalizer import FeatureNormalizer

ACTOR_TYPE_MONSTER = 1
RIVER_SPIRIT_CONFIG_ID = 6827


class MonsterProcess:
    def __init__(self, main_camp: int, main_hero_player_id: int):
        self.main_camp = main_camp
        self.main_hero_player_id = main_hero_player_id
        self.transform_camp2_to_camp1 = main_camp == 2
        self.normalizer = FeatureNormalizer()
        self._load_config()

    def _load_config(self):
        config = configparser.ConfigParser()
        config.optionxform = str
        cfg_path = os.path.join(os.path.dirname(__file__), "monster_feature_config.ini")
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
            (Config.ENTITY_SLOTS["monster"], Config.ENTITY_RAW_DIMS["monster"]),
            dtype=np.float32,
        )
        mask = np.zeros(Config.ENTITY_SLOTS["monster"], dtype=np.float32)

        self._my_hero = None
        for hero in frame_state.get("hero_states", []):
            if hero.get("runtime_id") == self.main_hero_player_id:
                self._my_hero = hero
                break

        monsters = [
            npc
            for npc in frame_state.get("npc_states", [])
            if npc.get("actor_type") == ACTOR_TYPE_MONSTER
        ]

        hx, hz = self._hero_xz()
        river_spirit = None
        others = []
        for m in monsters:
            if m.get("config_id") == RIVER_SPIRIT_CONFIG_ID:
                river_spirit = m
            else:
                others.append(m)
        others.sort(key=lambda m: self._dist(m, hx, hz))

        ordered = []
        if river_spirit is not None:
            ordered.append(river_spirit)
        ordered.extend(others)
        monsters = ordered[: Config.ENTITY_SLOTS["monster"]]

        for slot_idx, m in enumerate(monsters):
            mask[slot_idx] = 1.0
            self._cur_monster = m
            for f_idx, name in enumerate(self.feature_order):
                value = self.feature_funcs[name]()
                norm_func, *params = self.map_feature_to_norm[name]
                raw[slot_idx, f_idx] = float(norm_func(value, *params))
        return raw, mask

    def _dist(self, npc, hx, hz):
        loc = npc.get("location", {})
        return math.hypot(loc.get("x", 0) - hx, loc.get("z", 0) - hz)

    def _hero_xz(self):
        if not self._my_hero:
            return 0, 0
        loc = self._my_hero.get("location", {})
        return loc.get("x", 0), loc.get("z", 0)

    def _monster_xz(self):
        loc = self._cur_monster.get("location", {})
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

    def get_is_river_spirit(self):
        return 1.0 if self._cur_monster.get("config_id") == RIVER_SPIRIT_CONFIG_ID else 0.0

    def get_hp_rate(self):
        mh = self._cur_monster.get("max_hp", 0)
        if mh <= 0:
            return 0.0
        return self._cur_monster.get("hp", 0) / float(mh)

    def get_location_x(self):
        x, _ = self._monster_xz()
        return self._mirror_x(x)

    def get_location_z(self):
        _, z = self._monster_xz()
        return self._mirror_z(z)

    def get_relative_x(self):
        mx, _ = self._monster_xz()
        hx, _ = self._hero_xz()
        return self._mirror_x(mx - hx)

    def get_relative_z(self):
        _, mz = self._monster_xz()
        _, hz = self._hero_xz()
        return self._mirror_z(mz - hz)

    def get_distance(self):
        mx, mz = self._monster_xz()
        hx, hz = self._hero_xz()
        return math.hypot(mx - hx, mz - hz)

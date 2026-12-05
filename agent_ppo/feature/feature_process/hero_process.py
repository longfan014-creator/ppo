#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""HeroProcess - Stage 1 entity 重写.

输出 raw [2, 34] + mask [2]:
  slot 0 = 我方英雄 (camp == main_camp)
  slot 1 = 敌方英雄 (camp != main_camp)

镜像: 红方阵营 (main_camp=2) 下, location_x/z, forward_x/z,
      relative_to_main_x/z 全部 x/z 取反.

技能 slot 顺序固定 [0=普攻, 1=技能1, 2=技能2, 3=技能3, 4=召唤师, 5=回城].
"""
import configparser
import math
import os

import numpy as np

from agent_ppo.conf.conf import Config
from agent_ppo.feature.feature_process.feature_normalizer import FeatureNormalizer

SKILL_SLOT_TYPES = [0, 1, 2, 3, 4, 5]   # 普攻 / 1 / 2 / 3 / 召唤师 / 回城


class HeroProcess:
    def __init__(self, main_camp: int, main_hero_player_id: int):
        self.main_camp = main_camp
        self.main_hero_player_id = main_hero_player_id
        self.transform_camp2_to_camp1 = (main_camp == 2)
        self.normalizer = FeatureNormalizer()
        self._load_config()

    def _load_config(self):
        config = configparser.ConfigParser()
        config.optionxform = str
        cfg_path = os.path.join(os.path.dirname(__file__), "hero_feature_config.ini")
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
            (Config.ENTITY_SLOTS["hero"], Config.ENTITY_RAW_DIMS["hero"]),
            dtype=np.float32,
        )
        mask = np.zeros(Config.ENTITY_SLOTS["hero"], dtype=np.float32)

        # 定位双方英雄
        my_hero, enemy_hero = None, None
        for hero in frame_state.get("hero_states", []):
            if hero.get("camp") == self.main_camp:
                my_hero = hero
            else:
                enemy_hero = hero
        self._my_hero = my_hero
        self._main_hero_runtime_id = (
            my_hero.get("runtime_id", self.main_hero_player_id) if my_hero else None
        )
        self._enemy_hero_runtime_id = (
            enemy_hero.get("runtime_id") if enemy_hero else None
        )
        self._enemy_outer_tower = None
        self._enemy_outer_tower_runtime_id = None
        enemy_camp = 2 if self.main_camp == 1 else 1
        for npc in frame_state.get("npc_states", []):
            if npc.get("camp") == enemy_camp and npc.get("sub_type") == 21:
                self._enemy_outer_tower = npc
                self._enemy_outer_tower_runtime_id = npc.get("runtime_id")
                break

        for slot_idx, hero in enumerate([my_hero, enemy_hero]):
            if hero is None:
                continue
            mask[slot_idx] = 1.0
            self._cur_hero = hero
            self._cur_slot_is_self = (slot_idx == 0)
            for f_idx, name in enumerate(self.feature_order):
                value = self.feature_funcs[name]()
                norm_func, *params = self.map_feature_to_norm[name]
                raw[slot_idx, f_idx] = float(norm_func(value, *params))
        return raw, mask

    # ---- 镜像 helper ----
    def _mirror_x(self, x):
        if self.transform_camp2_to_camp1 and x != 100000:
            return -x
        return x

    def _mirror_z(self, z):
        if self.transform_camp2_to_camp1 and z != 100000:
            return -z
        return z

    def _hero_xz(self, hero=None):
        h = hero if hero else self._cur_hero
        loc = h.get("location", {})
        return loc.get("x", 0), loc.get("z", 0)

    # ---- feature funcs (顺序对应 ini) ----
    def get_alive(self):
        return 1.0 if self._cur_hero.get("hp", 0) > 0 else 0.0

    def get_camp_is_self(self):
        return 1.0 if self._cur_slot_is_self else 0.0

    def get_camp_visible(self):
        # camp_visible[main_camp - 1]: main_camp==1 → index 0
        cv = self._cur_hero.get("camp_visible", [True, True])
        idx = max(0, min(1, self.main_camp - 1))
        return 1.0 if cv[idx] else 0.0

    def get_is_in_grass(self):
        return 1.0 if self._cur_hero.get("is_in_grass", False) else 0.0

    def get_hp_rate(self):
        max_hp = self._cur_hero.get("max_hp", 0)
        if max_hp <= 0:
            return 0.0
        return self._cur_hero.get("hp", 0) / float(max_hp)

    def get_ep_rate(self):
        max_ep = self._cur_hero.get("max_ep", 0)
        if max_ep <= 0:
            return 0.0
        return self._cur_hero.get("ep", 0) / float(max_ep)

    def get_level(self):
        # 一般 1v1 最多 15 级
        return self._cur_hero.get("level", 0) / 15.0

    def get_exp_rate(self):
        # 简化: exp / 2000 当近似 (具体值取决于 level, 后续 Task 8.5 改进)
        return self._cur_hero.get("exp", 0) / 2000.0

    def get_money(self):
        return self._cur_hero.get("money", 0) / 10000.0

    def get_location_x(self):
        x, _ = self._hero_xz()
        return self._mirror_x(x)

    def get_location_z(self):
        _, z = self._hero_xz()
        return self._mirror_z(z)

    def get_forward_x(self):
        fwd = self._cur_hero.get("forward", {})
        return self._mirror_x(fwd.get("x", 0))

    def get_forward_z(self):
        fwd = self._cur_hero.get("forward", {})
        return self._mirror_z(fwd.get("z", 0))

    def get_relative_x(self):
        if not self._my_hero:
            return 0
        cx, _ = self._hero_xz()
        mx, _ = self._hero_xz(self._my_hero)
        return self._mirror_x(cx - mx)

    def get_relative_z(self):
        if not self._my_hero:
            return 0
        _, cz = self._hero_xz()
        _, mz = self._hero_xz(self._my_hero)
        return self._mirror_z(cz - mz)

    def get_distance(self):
        if not self._my_hero:
            return 0
        cx, cz = self._hero_xz()
        mx, mz = self._hero_xz(self._my_hero)
        return math.hypot(cx - mx, cz - mz)

    def get_attack_range(self):
        return self._cur_hero.get("attack_range", 0)

    def get_mov_spd(self):
        return self._cur_hero.get("mov_spd", 0)

    def get_atk_spd(self):
        return self._cur_hero.get("atk_spd", 0)

    def _opponent_hero_runtime_id(self):
        if self._cur_slot_is_self:
            return self._enemy_hero_runtime_id
        return self._main_hero_runtime_id

    def get_attack_target_is_opponent_hero(self):
        """当前英雄是否在攻击对方英雄（对线/换血）。"""
        opp = self._opponent_hero_runtime_id()
        if opp is None:
            return 0.0
        target = self._cur_hero.get("attack_target", 0)
        return 1.0 if target == opp else 0.0

    def get_attack_target_is_enemy_outer_tower(self):
        """当前英雄是否在攻击敌方外塔（推塔）。"""
        if not self._enemy_outer_tower_runtime_id:
            return 0.0
        target = self._cur_hero.get("attack_target", 0)
        return 1.0 if target == self._enemy_outer_tower_runtime_id else 0.0

    def get_targeted_by_enemy_outer_tower(self):
        """敌外塔是否正在攻击当前英雄（塔仇恨）。"""
        if not self._enemy_outer_tower:
            return 0.0
        target = self._enemy_outer_tower.get("attack_target", 0)
        return 1.0 if target == self._cur_hero.get("runtime_id") else 0.0

    # 技能 usable / cd helpers
    def _find_skill_slot(self, slot_type):
        slots = self._cur_hero.get("skill_state", {}).get("slot_states", [])
        for s in slots:
            if s.get("slot_type") == slot_type:
                return s
        return None

    def _make_skill_usable_getter(self, slot_type):
        def getter():
            s = self._find_skill_slot(slot_type)
            if s is None:
                return 0.0
            return 1.0 if s.get("usable") else 0.0
        return getter

    def _make_skill_cd_getter(self, slot_type):
        def getter():
            s = self._find_skill_slot(slot_type)
            if s is None:
                return 0.0
            cd_max = s.get("cooldown_max", 0)
            if cd_max <= 0:
                return 0.0
            return min(1.0, s.get("cooldown", 0) / float(cd_max))
        return getter


# 在类外注册 6 个 skill_usable + 6 个 skill_cd 方法到类上
for _slot in SKILL_SLOT_TYPES:
    setattr(
        HeroProcess,
        f"get_skill_usable_{_slot}",
        (lambda self, _s=_slot: HeroProcess._make_skill_usable_getter(self, _s)()),
    )
    setattr(
        HeroProcess,
        f"get_skill_cd_{_slot}",
        (lambda self, _s=_slot: HeroProcess._make_skill_cd_getter(self, _s)()),
    )

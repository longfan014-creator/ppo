#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""EntityFeatureProcess - Stage 1 entity 特征总入口."""
from typing import Dict

import numpy as np

from agent_ppo.feature.feature_process.bullet_process import BulletProcess
from agent_ppo.feature.feature_process.cake_process import CakeProcess
from agent_ppo.feature.feature_process.global_process import GlobalProcess
from agent_ppo.feature.feature_process.hero_process import HeroProcess
from agent_ppo.feature.feature_process.monster_process import MonsterProcess
from agent_ppo.feature.feature_process.organ_process import OrganProcess
from agent_ppo.feature.feature_process.soldier_process import SoldierProcess


class EntityFeatureProcess:
    """Compose all entity processors into a single dict-output API."""

    def __init__(self, main_camp: int, main_hero_player_id: int):
        self._init_processors(main_camp, main_hero_player_id)

    def _init_processors(self, main_camp: int, main_hero_player_id: int):
        self.main_camp = main_camp
        self.main_hero_player_id = main_hero_player_id
        kwargs = dict(main_camp=main_camp, main_hero_player_id=main_hero_player_id)
        self.hero = HeroProcess(**kwargs)
        self.organ = OrganProcess(**kwargs)
        self.soldier = SoldierProcess(**kwargs)
        self.monster = MonsterProcess(**kwargs)
        self.bullet = BulletProcess(**kwargs)
        self.cake = CakeProcess(**kwargs)
        self.global_proc = GlobalProcess(**kwargs)

    def reset(self, main_camp: int, main_hero_player_id: int):
        """Re-init when camp changes between episodes."""
        self._init_processors(main_camp, main_hero_player_id)

    def process(self, frame_state) -> Dict[str, np.ndarray]:
        hero_raw, hero_mask = self.hero.process(frame_state)
        tower_raw, tower_mask = self.organ.process(frame_state)
        soldier_raw, soldier_mask = self.soldier.process(frame_state)
        monster_raw, monster_mask = self.monster.process(frame_state)
        bullet_raw, bullet_mask = self.bullet.process(frame_state)
        cake_raw, cake_mask = self.cake.process(frame_state)
        global_raw = self.global_proc.process(frame_state)

        return {
            "hero_raw": hero_raw,
            "hero_mask": hero_mask,
            "tower_raw": tower_raw,
            "tower_mask": tower_mask,
            "soldier_raw": soldier_raw,
            "soldier_mask": soldier_mask,
            "monster_raw": monster_raw,
            "monster_mask": monster_mask,
            "bullet_raw": bullet_raw,
            "bullet_mask": bullet_mask,
            "cake_raw": cake_raw,
            "cake_mask": cake_mask,
            "global_raw": global_raw,
        }


# Backward-compatible alias for code still importing FeatureProcess during migration.
FeatureProcess = EntityFeatureProcess

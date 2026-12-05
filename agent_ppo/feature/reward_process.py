#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

奖励计算模块（Phase 2）。

- 零和: hp_point；tower_hp_point 对我方掉塔全罚、对敌塔掉血按点塔/血量/过度深入门控
- 我方差分/塑形: money, exp, ep_rate, hurt_to_hero, forward, wall_proximity, overextend, attack_tower, defend_tower
- 稀疏: last_hit, kill_hero, death_hero, cake_partial, regen_skill, recall_success
- 情境系数 farm_decay 作用于 money/exp/last_hit/forward
"""

import math

from agent_ppo.conf.conf import Config, GameConfig
from agent_ppo.feature.feature_process.cake_process import (
    CAKE_LOCATIONS_BY_CAMP,
    MATCH_RADIUS as CAKE_MATCH_RADIUS,
)

SUB_TYPE_LANE_SOLDIER = 11
SUB_TYPE_OUTER_TOWER = 21
ACTOR_TYPE_MONSTER = 1

_MAIN_DELTA_REWARD_NAMES = frozenset({"money", "exp", "ep_rate", "hurt_to_hero"})
_MAIN_ABSOLUTE_REWARD_NAMES = frozenset({
    "forward",
    "wall_proximity",
    "overextend",
    "attack_tower",
    "defend_tower",
})
_ZERO_SUM_REWARD_NAMES = frozenset({"tower_hp_point", "hp_point"})
_SURVIVAL_REWARD_NAMES = frozenset({"cake_partial", "regen_skill", "recall_success"})
_FARM_DECAY_REWARD_NAMES = frozenset({"money", "exp", "last_hit", "forward"})


def _get_main_hero(frame_data, camp):
    for hero in frame_data.get("hero_states", []):
        if hero.get("camp") == camp:
            return hero
    return None


def _get_outer_towers(frame_data, camp):
    main_tower, enemy_tower = None, None
    for organ in frame_data.get("npc_states", []):
        if organ.get("sub_type") != SUB_TYPE_OUTER_TOWER:
            continue
        if organ.get("camp") == camp:
            main_tower = organ
        else:
            enemy_tower = organ
    return main_tower, enemy_tower


def _hero_hp_rate(hero):
    if hero is None or hero.get("max_hp", 0) <= 0:
        return 0.0
    return hero["hp"] / float(hero["max_hp"])


def _dist_2d(ax, az, bx, bz):
    return math.hypot(ax - bx, az - bz)


def _tower_hp_push_scale(hp_rate):
    """残血时压低「敌塔掉血」正反馈，降低送塔换伤害动机。"""
    hi = GameConfig.TOWER_HP_PUSH_FULL_HP
    lo = GameConfig.TOWER_HP_PUSH_MIN_HP
    floor = GameConfig.TOWER_HP_LOW_HP_SCALE
    if hp_rate >= hi:
        return 1.0
    if hp_rate <= lo:
        return floor
    t = (hp_rate - lo) / (hi - lo)
    return floor + t * (1.0 - floor)


def _in_enemy_outer_tower_range(main_hero, enemy_tower):
    if not main_hero or not enemy_tower or enemy_tower.get("hp", 0) <= 0:
        return False
    hx = main_hero["location"]["x"]
    hz = main_hero["location"]["z"]
    loc = enemy_tower.get("location", {})
    dist = _dist_2d(hx, hz, loc.get("x", 0), loc.get("z", 0))
    atk_range = enemy_tower.get("attack_range", 0)
    return atk_range > 0 and dist <= atk_range


def _buff_config_ids(hero):
    ids = set()
    if hero is None:
        return ids
    buff_state = hero.get("buff_state") or {}
    for skill in buff_state.get("buff_skills") or []:
        cid = skill.get("configId", skill.get("config_id"))
        if cid is not None:
            ids.add(int(cid))
    return ids


def _cake_near_main_slot(frame_data, main_camp):
    if main_camp not in CAKE_LOCATIONS_BY_CAMP:
        return False
    tx, tz = CAKE_LOCATIONS_BY_CAMP[main_camp]["main"]
    for cake in frame_data.get("cakes") or []:
        loc = cake.get("collider", {}).get("location", {})
        cx, cz = loc.get("x", 0), loc.get("z", 0)
        if _dist_2d(cx, cz, tx, tz) <= CAKE_MATCH_RADIUS:
            return True
    return False


def _dist_to_main_cake(hero, main_camp):
    if hero is None or main_camp not in CAKE_LOCATIONS_BY_CAMP:
        return float("inf")
    tx, tz = CAKE_LOCATIONS_BY_CAMP[main_camp]["main"]
    loc = hero.get("location", {})
    return _dist_2d(loc.get("x", 0), loc.get("z", 0), tx, tz)


class RewardStruct:
    """单个奖励子项在相邻帧之间的状态缓存。"""

    def __init__(self, m_weight=0.0):
        self.cur_frame_value = 0.0
        self.last_frame_value = 0.0
        self.value = 0.0
        self.weight = m_weight
        self.min_value = -1
        self.is_first_arrive_center = True


def init_calc_frame_map():
    """按 GameConfig.REWARD_WEIGHT_DICT 初始化奖励子项。"""
    calc_frame_map = {}
    for key, weight in GameConfig.REWARD_WEIGHT_DICT.items():
        calc_frame_map[key] = RewardStruct(weight)
    return calc_frame_map


class GameRewardManager:
    """按主控英雄视角计算每一帧奖励。"""

    def __init__(self, main_hero_runtime_id):
        self.main_hero_player_id = main_hero_runtime_id
        self.main_hero_camp = -1
        self.main_hero_hp = -1
        self.main_hero_organ_hp = -1
        self.m_reward_value = {}
        self.m_last_frame_no = -1
        self.m_cur_calc_frame_map = init_calc_frame_map()
        self.m_main_calc_frame_map = init_calc_frame_map()
        self.m_enemy_calc_frame_map = init_calc_frame_map()
        self.m_init_calc_frame_map = {}
        self.time_scale_arg = GameConfig.TIME_SCALE_ARG
        self.m_main_hero_config_id = -1
        self.m_each_level_max_exp = {}

        self._hp_rate_before = 0.0
        self._prev_buff_ids = set()
        self._recall_pending = None
        self._prev_dist_own_tower = None
        self._last_hurt_norm = 0.0
        self._episode_cake_count = 0
        self._episode_regen_count = 0
        self._episode_recall_count = 0
        self._last_cake_frame = -10**9
        self._last_regen_frame = -10**9
        self._ctx = {}

    def init_max_exp_of_each_hero(self):
        """初始化英雄每级最大经验值；当前奖励未使用，保留给扩展奖励项。"""
        self.m_each_level_max_exp.clear()
        self.m_each_level_max_exp[1] = 160
        self.m_each_level_max_exp[2] = 298
        self.m_each_level_max_exp[3] = 446
        self.m_each_level_max_exp[4] = 524
        self.m_each_level_max_exp[5] = 613
        self.m_each_level_max_exp[6] = 713
        self.m_each_level_max_exp[7] = 825
        self.m_each_level_max_exp[8] = 950
        self.m_each_level_max_exp[9] = 1088
        self.m_each_level_max_exp[10] = 1240
        self.m_each_level_max_exp[11] = 1406
        self.m_each_level_max_exp[12] = 1585
        self.m_each_level_max_exp[13] = 1778
        self.m_each_level_max_exp[14] = 1984

    def result(self, frame_data):
        """对外入口：根据当前帧返回各奖励子项和 reward_sum。"""
        self.init_max_exp_of_each_hero()
        self.frame_data_process(frame_data)
        self.get_reward(frame_data, self.m_reward_value)

        frame_no = frame_data["frame_no"]
        if self.time_scale_arg > 0:
            for key in self.m_reward_value:
                self.m_reward_value[key] *= math.pow(0.6, 1.0 * frame_no / self.time_scale_arg)

        self._prev_buff_ids = self._ctx.get("buff_ids", set())
        self._hp_rate_before = self._ctx.get("hp_rate", 0.0)

        return self.m_reward_value

    def _compute_context(self, frame_data):
        main_hero = _get_main_hero(frame_data, self.main_hero_camp)
        main_tower, enemy_tower = _get_outer_towers(frame_data, self.main_hero_camp)
        hp_rate = _hero_hp_rate(main_hero)
        hp_before = self._hp_rate_before
        hp_delta = hp_rate - hp_before
        in_tower = _in_enemy_outer_tower_range(main_hero, enemy_tower)
        targeting_tower = False
        if main_hero and enemy_tower:
            targeting_tower = main_hero.get("attack_target") == enemy_tower.get("runtime_id")
        overextended = in_tower and hp_rate < GameConfig.HP_OVEREXTEND_THRESHOLD
        farm_decay = 1.0
        if overextended or (in_tower and not targeting_tower):
            farm_decay = GameConfig.FARM_DECAY_FACTOR
        return {
            "main_hero": main_hero,
            "enemy_tower": enemy_tower,
            "main_tower": main_tower,
            "hp_rate": hp_rate,
            "hp_before": hp_before,
            "hp_delta": hp_delta,
            "in_tower": in_tower,
            "targeting_tower": targeting_tower,
            "overextended": overextended,
            "farm_decay": farm_decay,
            "frame_no": frame_data.get("frame_no", 0),
            "buff_ids": _buff_config_ids(main_hero),
            "dist_cake": _dist_to_main_cake(main_hero, self.main_hero_camp),
        }

    def set_cur_calc_frame_vec(self, cul_calc_frame_map, frame_data, camp):
        """计算指定阵营在当前帧的奖励子项原始值。"""
        main_hero = _get_main_hero(frame_data, camp)
        main_tower, enemy_tower = _get_outer_towers(frame_data, camp)
        is_main_camp = camp == self.main_hero_camp

        for reward_name, reward_struct in cul_calc_frame_map.items():
            reward_struct.last_frame_value = reward_struct.cur_frame_value

            if not is_main_camp and reward_name not in _ZERO_SUM_REWARD_NAMES:
                reward_struct.cur_frame_value = 0.0
                continue

            if reward_name == "tower_hp_point":
                if main_tower is None or main_tower.get("max_hp", 0) <= 0:
                    reward_struct.cur_frame_value = 0.0
                else:
                    reward_struct.cur_frame_value = main_tower["hp"] / float(main_tower["max_hp"])
            elif reward_name == "hp_point":
                reward_struct.cur_frame_value = _hero_hp_rate(main_hero)
            elif reward_name == "forward":
                reward_struct.cur_frame_value = self.calculate_forward(main_hero, main_tower, enemy_tower)
            elif reward_name == "wall_proximity":
                reward_struct.cur_frame_value = self.calculate_wall_proximity(main_hero)
            elif reward_name == "money":
                reward_struct.cur_frame_value = (
                    main_hero.get("money", 0) / float(GameConfig.MONEY_NORM) if main_hero else 0.0
                )
            elif reward_name == "exp":
                reward_struct.cur_frame_value = (
                    main_hero.get("exp", 0) / float(GameConfig.EXP_NORM) if main_hero else 0.0
                )
            elif reward_name == "ep_rate":
                if main_hero and main_hero.get("max_ep", 0) > 0:
                    reward_struct.cur_frame_value = main_hero["ep"] / float(main_hero["max_ep"])
                else:
                    reward_struct.cur_frame_value = 0.0
            elif reward_name == "hurt_to_hero":
                reward_struct.cur_frame_value = (
                    main_hero.get("total_hurt_to_hero", 0) / float(GameConfig.HURT_TO_HERO_NORM)
                    if main_hero else 0.0
                )
            elif reward_name == "overextend":
                reward_struct.cur_frame_value = (
                    GameConfig.OVEREXTEND_PENALTY_RAW
                    if self._ctx.get("overextended")
                    else 0.0
                )
            elif reward_name == "attack_tower":
                reward_struct.cur_frame_value = (
                    GameConfig.ATTACK_TOWER_SHAPING if self._ctx.get("targeting_tower") else 0.0
                )
            elif reward_name == "defend_tower":
                reward_struct.cur_frame_value = self._calc_defend_tower_shaping(
                    frame_data, main_hero, main_tower
                )
            elif reward_name in _SURVIVAL_REWARD_NAMES:
                reward_struct.cur_frame_value = 0.0

    def _calc_defend_tower_shaping(self, frame_data, main_hero, main_tower):
        if main_hero is None or main_tower is None:
            self._prev_dist_own_tower = None
            return 0.0
        own_rt = main_tower.get("runtime_id")
        threatened = False
        for npc in frame_data.get("npc_states", []):
            if npc.get("sub_type") != SUB_TYPE_LANE_SOLDIER:
                continue
            if npc.get("camp") == self.main_hero_camp:
                continue
            if npc.get("attack_target") == own_rt:
                threatened = True
                break
        if not threatened:
            self._prev_dist_own_tower = None
            return 0.0
        loc = main_hero["location"]
        dist = _dist_2d(
            loc["x"], loc["z"],
            main_tower["location"]["x"], main_tower["location"]["z"],
        )
        val = 0.0
        if self._prev_dist_own_tower is not None and dist < self._prev_dist_own_tower:
            val = GameConfig.DEFEND_TOWER_SHAPING
        self._prev_dist_own_tower = dist
        return val

    def _calc_tower_hp_point(self, main_map, enemy_map):
        """敌外塔掉血奖励：环境无伤害来源字段，用 attack_target 区分点塔 vs 兵线磨塔。"""
        main_delta = main_map.cur_frame_value - main_map.last_frame_value
        enemy_delta = enemy_map.cur_frame_value - enemy_map.last_frame_value
        # 我方外塔受损：始终全额计入（main_delta 通常为负）
        value = main_delta
        enemy_credit = max(0.0, -enemy_delta)
        if enemy_credit <= 0:
            return value
        gate = (
            1.0
            if self._ctx.get("targeting_tower")
            else GameConfig.TOWER_HP_PASSIVE_SCALE
        )
        hp_scale = _tower_hp_push_scale(self._ctx.get("hp_rate", 1.0))
        credit = enemy_credit * gate * hp_scale
        if self._ctx.get("overextended"):
            credit *= GameConfig.TOWER_HP_OVEREXTEND_SCALE
        return value + credit

    def _calc_hero_kill_death(self, frame_data):
        """本帧英雄击杀/死亡次数（仅 hero runtime_id）。"""
        kills = 0.0
        deaths = 0.0
        hero_runtime_ids = {h.get("runtime_id") for h in frame_data.get("hero_states", [])}
        for dead in frame_data.get("frame_action", {}).get("dead_action", []):
            death_info = dead.get("death", {})
            if death_info.get("runtime_id") not in hero_runtime_ids:
                continue
            if death_info.get("camp") == self.main_hero_camp:
                deaths += 1.0
            elif death_info.get("camp") and death_info.get("camp") != self.main_hero_camp:
                kills += 1.0
        return kills, deaths

    def _calc_last_hit(self, frame_data):
        count = 0
        for dead in frame_data.get("frame_action", {}).get("dead_action", []):
            killer = dead.get("killer", {})
            death = dead.get("death", {})
            if killer.get("runtime_id") != self.main_hero_player_id:
                continue
            sub_type = death.get("sub_type")
            actor_type = death.get("actor_type")
            if sub_type == SUB_TYPE_LANE_SOLDIER or actor_type == ACTOR_TYPE_MONSTER:
                count += 1
        return float(count)

    def calculate_forward(self, main_hero, main_tower, enemy_tower):
        if main_hero is None or main_tower is None or enemy_tower is None:
            return 0.0
        if main_hero["hp"] / main_hero["max_hp"] <= GameConfig.HP_FORWARD_MIN:
            return 0.0
        hero_pos = (main_hero["location"]["x"], main_hero["location"]["z"])
        main_tower_pos = (main_tower["location"]["x"], main_tower["location"]["z"])
        enemy_tower_pos = (enemy_tower["location"]["x"], enemy_tower["location"]["z"])
        dist_hero2emy = math.hypot(
            hero_pos[0] - enemy_tower_pos[0],
            hero_pos[1] - enemy_tower_pos[1],
        )
        dist_main2emy = math.hypot(
            main_tower_pos[0] - enemy_tower_pos[0],
            main_tower_pos[1] - enemy_tower_pos[1],
        )
        if dist_hero2emy >= dist_main2emy:
            return 0.0
        dx = enemy_tower_pos[0] - main_tower_pos[0]
        if abs(dx) < 1e-6:
            progress = 0.0
        else:
            progress = max(0.0, min(1.0, (hero_pos[0] - main_tower_pos[0]) / dx))
        ideal_z = main_tower_pos[1] + progress * (enemy_tower_pos[1] - main_tower_pos[1])
        offset = abs(hero_pos[1] - ideal_z)
        tolerance = GameConfig.FORWARD_LANE_TOLERANCE
        soft_band = GameConfig.FORWARD_SOFT_BAND
        if offset < tolerance:
            lane_factor = 1.0
        else:
            lane_factor = max(0.0, 1.0 - (offset - tolerance) / soft_band)
        forward_progress = (dist_main2emy - dist_hero2emy) / dist_main2emy
        return lane_factor * forward_progress

    def calculate_wall_proximity(self, main_hero):
        if main_hero is None:
            return 0.0
        x = main_hero["location"]["x"]
        z = main_hero["location"]["z"]
        half = float(Config.MAP_HALF)
        wall_distances = [
            max(0.0, (half - x) / half),
            max(0.0, (half + x) / half),
            max(0.0, (half - z) / half),
            max(0.0, (half + z) / half),
        ]
        threshold = GameConfig.WALL_PROXIMITY_THRESHOLD
        proximity = sum(max(0.0, threshold - wd) for wd in wall_distances)
        return -GameConfig.WALL_PROXIMITY_PENALTY_COEF * proximity

    def frame_data_process(self, frame_data):
        main_camp, enemy_camp = -1, -1
        for hero in frame_data["hero_states"]:
            if hero["runtime_id"] == self.main_hero_player_id:
                main_camp = hero["camp"]
                self.main_hero_camp = main_camp
            else:
                enemy_camp = hero["camp"]
        self._ctx = self._compute_context(frame_data)
        self.set_cur_calc_frame_vec(self.m_main_calc_frame_map, frame_data, main_camp)
        self.set_cur_calc_frame_vec(self.m_enemy_calc_frame_map, frame_data, enemy_camp)

    def _update_recall_window(self, ctx):
        frame_no = ctx["frame_no"]
        hp_rate = ctx["hp_rate"]
        hp_before = ctx["hp_before"]
        if self._recall_pending is None:
            if hp_before < GameConfig.RECALL_HP_BEFORE_MAX and hp_rate > hp_before + 0.05:
                self._recall_pending = {"start_frame": frame_no, "hp_before": hp_before}
        elif frame_no - self._recall_pending["start_frame"] > GameConfig.RECALL_WINDOW_FRAMES:
            self._recall_pending = None

    def _near_home(self, ctx):
        if ctx["dist_cake"] < GameConfig.RECALL_HOME_DIST:
            return True
        main_tower = ctx["main_tower"]
        main_hero = ctx["main_hero"]
        if main_tower and main_hero:
            loc = main_hero["location"]
            return _dist_2d(
                loc["x"], loc["z"],
                main_tower["location"]["x"], main_tower["location"]["z"],
            ) < GameConfig.RECALL_HOME_DIST
        return False

    def _would_be_cake_partial(self, ctx, frame_data):
        return (
            ctx["hp_before"] < GameConfig.CAKE_HP_BEFORE_MAX
            and ctx["dist_cake"] < GameConfig.CAKE_HEAL_DIST
            and _cake_near_main_slot(frame_data, self.main_hero_camp)
            and GameConfig.CAKE_HP_DELTA_MIN <= ctx["hp_delta"] <= GameConfig.CAKE_HP_DELTA_MAX
        )

    def _try_recall_success(self, ctx):
        if ctx["hp_before"] <= 1e-6:
            return 0.0
        if self._episode_recall_count >= GameConfig.RECALL_EPISODE_MAX:
            return 0.0
        pending = self._recall_pending
        if pending is None:
            return 0.0
        if pending["hp_before"] >= GameConfig.RECALL_HP_BEFORE_MAX:
            return 0.0
        if ctx["hp_rate"] < GameConfig.RECALL_HP_AFTER_MIN:
            return 0.0
        if not self._near_home(ctx):
            return 0.0
        self._episode_recall_count += 1
        self._recall_pending = None
        return 1.0

    def _try_regen_skill(self, ctx, frame_data):
        if ctx["hp_before"] <= 1e-6:
            return 0.0
        if self._episode_regen_count >= GameConfig.REGEN_EPISODE_MAX:
            return 0.0
        if ctx["frame_no"] - self._last_regen_frame < GameConfig.REGEN_COOLDOWN_FRAMES:
            return 0.0
        new_buff = (
            GameConfig.BUFF_ID_REGEN_SKILL in ctx["buff_ids"]
            and GameConfig.BUFF_ID_REGEN_SKILL not in self._prev_buff_ids
        )
        hp_ok = (
            ctx["hp_before"] < GameConfig.REGEN_HP_BEFORE_MAX
            and GameConfig.REGEN_HP_DELTA_MIN <= ctx["hp_delta"] <= GameConfig.REGEN_HP_DELTA_MAX
        )
        if not (new_buff or hp_ok):
            return 0.0
        if self._would_be_cake_partial(ctx, frame_data):
            return 0.0
        scale = 1.0
        if ctx["hp_before"] <= GameConfig.REGEN_CRITICAL_HP or ctx["in_tower"]:
            scale = GameConfig.REGEN_CRITICAL_SCALE
        self._episode_regen_count += 1
        self._last_regen_frame = ctx["frame_no"]
        return 1.0 * scale

    def _try_cake_partial(self, ctx, frame_data):
        if ctx["hp_before"] <= 1e-6:
            return 0.0
        if self._episode_cake_count >= GameConfig.CAKE_EPISODE_MAX:
            return 0.0
        if ctx["frame_no"] - self._last_cake_frame < GameConfig.CAKE_COOLDOWN_FRAMES:
            return 0.0
        if not self._would_be_cake_partial(ctx, frame_data):
            return 0.0
        scale = 1.0
        if ctx["hp_before"] <= GameConfig.CAKE_CRITICAL_HP:
            scale = GameConfig.CAKE_CRITICAL_SCALE
        self._episode_cake_count += 1
        self._last_cake_frame = ctx["frame_no"]
        return 1.0 * scale

    def _evaluate_survival_events(self, frame_data):
        ctx = self._ctx
        self._update_recall_window(ctx)
        recall = self._try_recall_success(ctx)
        if recall > 0:
            return {"recall_success": recall, "regen_skill": 0.0, "cake_partial": 0.0}
        regen = self._try_regen_skill(ctx, frame_data)
        if regen > 0:
            return {"recall_success": 0.0, "regen_skill": regen, "cake_partial": 0.0}
        cake = self._try_cake_partial(ctx, frame_data)
        return {"recall_success": 0.0, "regen_skill": 0.0, "cake_partial": cake}

    def get_reward(self, frame_data, reward_dict):
        reward_dict.clear()
        reward_sum = 0.0
        farm_decay = self._ctx.get("farm_decay", 1.0)
        kill_hero, death_hero = self._calc_hero_kill_death(frame_data)

        for reward_name, reward_struct in self.m_cur_calc_frame_map.items():
            if reward_name in _SURVIVAL_REWARD_NAMES:
                continue
            if reward_name in _MAIN_ABSOLUTE_REWARD_NAMES:
                reward_struct.value = self.m_main_calc_frame_map[reward_name].cur_frame_value
            elif reward_name == "hurt_to_hero":
                cur = self.m_main_calc_frame_map[reward_name].cur_frame_value
                reward_struct.value = cur - self._last_hurt_norm
                self._last_hurt_norm = cur
            elif reward_name in _MAIN_DELTA_REWARD_NAMES - {"hurt_to_hero"}:
                main_map = self.m_main_calc_frame_map[reward_name]
                reward_struct.value = main_map.cur_frame_value - main_map.last_frame_value
            elif reward_name == "last_hit":
                reward_struct.value = self._calc_last_hit(frame_data)
            elif reward_name == "kill_hero":
                reward_struct.value = kill_hero
            elif reward_name == "death_hero":
                reward_struct.value = -death_hero
            elif reward_name == "tower_hp_point":
                reward_struct.value = self._calc_tower_hp_point(
                    self.m_main_calc_frame_map[reward_name],
                    self.m_enemy_calc_frame_map[reward_name],
                )
            else:
                main_map = self.m_main_calc_frame_map[reward_name]
                enemy_map = self.m_enemy_calc_frame_map[reward_name]
                reward_struct.value = (
                    main_map.cur_frame_value - main_map.last_frame_value
                ) - (enemy_map.cur_frame_value - enemy_map.last_frame_value)

            if reward_name in _FARM_DECAY_REWARD_NAMES:
                reward_struct.value *= farm_decay

            reward_sum += reward_struct.value * reward_struct.weight
            reward_dict[reward_name] = reward_struct.value

        survival = self._evaluate_survival_events(frame_data)
        for name, raw in survival.items():
            reward_dict[name] = raw
            reward_sum += raw * self.m_cur_calc_frame_map[name].weight

        reward_dict["reward_sum"] = reward_sum

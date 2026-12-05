#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

V8 自定义监控面板配置 (精简到 28 个面板)。

平台规则:
- 面板名 / 组名: 1~20 字符, 仅中英文 / 数字 / _ / - / 空格
- 禁用: . , ( ) : ↑ ↓ → ★ ✓ 等符号
- 全部纯中文短语, 避免空格/英文混排引发的边界情况

设计原则:
- 监控面板**只服务于"判断模型有没有问题"**, 不堆调试细节
- 按诊断优先级排序: 胜负结果 → 动作合理性 → 奖励 → 训练健康度
- 同一含义不重复 (例如 train_value_loss 和 value_loss 只保留一个)

分组速查 (28 个面板):
- 胜负结果      (4): 胜率/塔血/局长/经济 - 最终目标
- 战斗指标      (4): 击杀/死亡/伤害对/伤害被 - 行为效果
- 奖励子项      (8): 推塔/击杀/死亡/对伤/过度深入/点塔/守塔/事件次数 - 队友 reward 设计
- 训练健康度    (8): 损失三项+KL+裁剪+优势+梯度+学习率 - PPO 核心
- 加速诊断      (4): 执行轮次/早停/小批数/NaN跳过 - V8 训练循环本身

健康区间速查 (训练时对照本文件):
- approx_kl:     0.005 ~ 0.025; >0.05 触发 V8 早停
- clip_fraction: 0.1 ~ 0.3; <0.05 学得太慢, >0.5 步长过大
- value_loss:    平滑下降; 突然尖峰 = 异常 reward
- policy_loss:   -0.1 ~ 0.1 小幅波动; 单调上升 = 退化
- grad_norm:     0.5 ~ 5; 长期撞 GRAD_CLIP_RANGE 上限 = lr 太大
- advantage_mean:归一化后约 0
- advantage_std: 归一化后约 1
- ppo_epochs:    接近上限 2 = 健康; 长期 <2 = KL 早停频繁
- nan 跳过:      累计 0 = 健康; 持续 >0 = 样本脏 / reward 异常
"""

from kaiwudrl.common.monitor.monitor_config_builder import MonitorConfigBuilder


def _add_panel(monitor, key, panel_name, precision="0.01"):
    """精度默认 0.01, 因为多数指标在 0.001~10 量级, 0.01 足够区分趋势。"""
    return (
        monitor.add_panel(name=panel_name, name_en=key, type="line")
        .add_metric(metrics_name=key, expr=f"round(avg({key}{{}}), {precision})")
        .end_panel()
    )


def _add_group(monitor, cn, en, panels):
    g = monitor.add_group(group_name=cn, group_name_en=en)
    for entry in panels:
        if len(entry) == 3:
            key, name, prec = entry
        else:
            key, name = entry
            prec = "0.01"
        g = _add_panel(g, key, name, prec)
    return g.end_group()


def build_monitor():
    """V8 训练监控面板: 8 + 8 + 4 + 4 + 4 = 28 个面板。"""
    monitor = MonitorConfigBuilder().title("V8智能决策1v1")

    # ====================================================================
    # 组 1: 胜负结果 - 终极目标 (4 个)
    # 看这里:
    #   主胜率应随训练上升; 长期为 0 = 训练失效;
    #   塔血量差异 = 推塔能力; 局长越短赢得越彻底; 经济反映装备碾压
    # ====================================================================
    monitor = _add_group(monitor, "胜负结果", "outcomes", [
        ("win_rate", "胜率", "0.0001"),
        ("self_tower_hp", "己塔剩余血量"),
        ("enemy_tower_hp", "敌塔剩余血量"),
        ("frame", "对局总帧数"),
    ])

    # ====================================================================
    # 组 2: 战斗指标 - 行为效果 (4 个)
    # 看这里:
    #   击杀 / 死亡 比例反映对线博弈; 对英雄伤害反映输出能力;
    #   每帧经济反映 farm 效率
    # ====================================================================
    monitor = _add_group(monitor, "战斗指标", "combat", [
        ("kill", "击杀数"),
        ("death", "死亡数"),
        ("hurt_to_hero", "对英雄伤害每帧"),
        ("money_per_frame", "经济每帧"),
    ])

    # ====================================================================
    # 组 3: 奖励子项 - reward shaping 是否平衡 (8 个)
    # 看这里:
    #   任意单项加权贡献远大于其他项 = shaping 失衡, 模型被牵着走
    #   过度深入应该是负值, 持续接近 0 = 模型不敢出塔; 极负 = 莽夫
    #   神符/恢复/回城次数: 反映保命行为习得程度
    # ====================================================================
    monitor = _add_group(monitor, "奖励子项", "rewards", [
        ("rw_tower", "推塔加权贡献"),
        ("rw_kill", "击杀加权贡献"),
        ("rw_death", "死亡加权贡献"),
        ("rw_hurt_hero", "对英雄伤害加权"),
        ("rw_overextend", "过度深入惩罚"),
        ("rw_attack_twr", "点塔塑形"),
        ("rw_defend_twr", "守塔塑形"),
        ("ev_cake", "神符回血次数"),
    ])

    # ====================================================================
    # 组 4: 训练健康度 - PPO 单步是否稳定 (8 个, 核心)
    # 健康区间:
    #   approx_kl       0.005 ~ 0.025; 超 0.05 触发早停
    #   clip_fraction   0.1 ~ 0.3
    #   value_loss      平滑下降; 突然尖峰 = 异常 reward
    #   policy_loss     -0.1 ~ 0.1 小幅波动
    #   grad_norm       0.5 ~ 5; 撞上限 = lr 太大
    #   advantage 均值  约 0; 标准差 约 1
    # ====================================================================
    monitor = _add_group(monitor, "训练健康度", "train_health", [
        ("total_loss", "总损失"),
        ("value_loss", "价值损失"),
        ("policy_loss", "策略损失"),
        ("entropy_loss", "熵项"),
        ("approx_kl", "近似散度", "0.0001"),
        ("clip_fraction", "裁剪比例", "0.0001"),
        ("grad_norm", "梯度范数", "0.0001"),
        ("advantage_std", "优势标准差", "0.0001"),
    ])

    # ====================================================================
    # 组 5: 加速诊断 - V8 训练循环本身是否生效 (4 个)
    # 看这里:
    #   实际执行轮次: 接近上限 2 = 健康; 长期 <2 = KL 早停频繁 lr 过大
    #   本批平均散度: <0.03 = 健康; 接近 0.03 = 接近触发
    #   实际小批数:    动态切分结果
    #   累计异常跳过:  0 = 健康; 持续累积 = 样本脏 / reward 异常
    # ====================================================================
    monitor = _add_group(monitor, "加速诊断", "accel", [
        ("ppo_epochs_executed", "实际执行轮次"),
        ("kl_running_mean", "本批平均散度", "0.0001"),
        ("v8_num_mini_batches", "实际小批数"),
        ("v8_nonfinite_skips_total", "累计异常跳过"),
    ])

    return monitor.build()

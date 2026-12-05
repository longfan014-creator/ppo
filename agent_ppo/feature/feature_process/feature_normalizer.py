#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2024 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

特征归一化工具。

hero_feature_config.ini 和 organ_feature_config.ini 中用字符串描述每个特征的
归一化方式，本类负责把配置解析成可调用函数，并在特征处理阶段统一执行。

开发指南对应关系：
- 特征最好归一化到 0~1 附近，便于神经网络稳定训练。
- 原始帧数据中的坐标、血量、经济等量纲差异很大，直接输入会让大数值特征主导梯度。
- 新增归一化方法时，需要在 parse_config 中新增 method 分支。
"""


class FeatureNormalizer:
    """提供 one-hot 和 min-max 两类基础归一化方法。"""

    def __init__(self):
        pass

    def one_hot(self, value, value_list, compare_method):
        """按配置列表做 one-hot 编码，目前只支持等值比较。"""
        # one_hot 适合离散枚举特征，例如是否存活、阵营、技能状态类别等。
        # value_list 的顺序就是输出向量顺序。
        if compare_method != "eq":
            raise ValueError("Unsupported compare method: " + compare_method)
        return [1 if value == v else 0 for v in value_list]

    def min_max(self, value, min_value, max_value):
        """把数值按 [min_value, max_value] 裁剪并归一化到 [0, 1]。"""
        # min/max 范围应根据数据协议和实际环境取值设置。
        # 范围太窄会导致大量值被裁到 0 或 1，损失细节；
        # 范围太宽会让有效变化过小，网络难以感知。
        if value <= min_value:
            return 0
        if value >= max_value:
            return 1
        return (value - min_value) / (max_value - min_value)

    def clamped_min_max(self, value, min_value, max_value):
        """越界 clamp 到 [0, 1]，不外推到区间外。"""
        if value < min_value:
            return 0.0
        if value > max_value:
            return 1.0
        if max_value == min_value:
            return 0.0
        return (value - min_value) / (max_value - min_value)

    def passthrough(self, value):
        """已归一化字段直接透传。"""
        return value

    def parse_config(self, config_list):
        """
        解析配置字符串。

        示例:
            "location_x:min_max:-60000:60000"
            "is_alive:one_hot:1:eq"
        """
        # 配置格式统一为：
        # feature_name:method:param1:param2:...
        #
        # 当前支持：
        # - one_hot:value1:value2:...:eq
        # - min_max:min_value:max_value
        #
        # 返回值中的函数对象会在 HeroProcess/OrganProcess 中直接调用，
        # 因此参数类型在这里就要转换好，例如 int。
        config_dict = {}
        for config_str in config_list:
            parts = config_str.split(":")
            feature_name = parts[0]
            method = parts[1]
            if method == "one_hot":
                values = list(map(int, parts[2:-1]))
                compare_method = parts[-1]
                config_dict[feature_name] = (self.one_hot, values, compare_method)
            elif method == "min_max":
                min_value = float(parts[2])
                max_value = float(parts[3])
                config_dict[feature_name] = (self.min_max, min_value, max_value)
            elif method == "clamped_min_max":
                min_value = float(parts[2])
                max_value = float(parts[3])
                config_dict[feature_name] = (self.clamped_min_max, min_value, max_value)
            elif method == "passthrough":
                config_dict[feature_name] = (self.passthrough,)
            else:
                raise ValueError("Unsupported method: " + method)
        return config_dict

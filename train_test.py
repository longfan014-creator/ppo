#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

本文件是本地 train_test 联调入口。
它通过 KaiwuDRL 提供的 run_train_test 启动指定算法，适合在提交前快速确认
算法包、配置文件、样本流和模型保存流程是否能完整跑通。
"""

from kaiwudrl.common.utils.train_test_utils import run_train_test

# 运行 train_test 前需要选择算法名称；可选值必须在 algorithm_name_list 中。
# 当前代码包内置两个算法目录：
# - ppo: 已实现的 PPO 训练示例。
# - diy: 留给参赛者自定义算法的模板。
algorithm_name_list = ["ppo", "diy"]
algorithm_name = "ppo"


if __name__ == "__main__":
    # env_vars 会覆盖默认训练配置，让本地联调更快、更轻量。
    # replay_buffer_capacity: 缩小样本池容量，减少等待样本填充的时间。
    # preload_ratio: 样本池达到该容量比例后开始训练。
    # train_batch_size: 小批量训练，便于快速暴露数据维度或模型错误。
    # dump_model_freq: 高频保存模型，验证 ckpt 输出链路。
    run_train_test(
        algorithm_name=algorithm_name,
        algorithm_name_list=algorithm_name_list,
        env_vars={
            "replay_buffer_capacity": "10",
            "preload_ratio": "1.0",
            "train_batch_size": "2",
            "dump_model_freq": "1",
            # 联调时再设 STAGE1_DEBUG=1（aisrv/learner 日志搜 [STAGE1_DEBUG]）
        },
    )

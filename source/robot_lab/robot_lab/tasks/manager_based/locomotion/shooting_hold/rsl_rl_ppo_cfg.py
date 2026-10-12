# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.shooting_stability.rsl_rl_ppo_cfg import (
    DeeproboticsQ25ShootingStabilityPpoCfg,
)


@configclass
class DeeproboticsQ25ShootingHoldPpoCfg(DeeproboticsQ25ShootingStabilityPpoCfg):
    """靶正对项目：独立日志目录。

    动作在环境里裁到 ±1，对数概率仍按裁剪前的高斯计算。
    初始标准差 1.0、熵系数 0.01 会把均值漂到几十（2026-09-01 run，std≈16）。
    """

    experiment_name = "deeprobotics_q25_shooting_hold"

    def __post_init__(self):
        self.policy.init_noise_std = 0.2
        self.algorithm.entropy_coef = 0.003

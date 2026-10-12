# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.shooting_stability.rsl_rl_ppo_cfg import (
    DeeproboticsQ25ShootingStabilityPpoCfg,
)


@configclass
class DeeproboticsQ25ShootingShootPpoCfg(DeeproboticsQ25ShootingStabilityPpoCfg):
    """射击项目：独立日志目录。与 Hold 相同，避免动作标准差漂到十几。"""

    experiment_name = "deeprobotics_q25_shooting_shoot"

    def __post_init__(self):
        self.policy.init_noise_std = 0.2
        self.algorithm.entropy_coef = 0.003

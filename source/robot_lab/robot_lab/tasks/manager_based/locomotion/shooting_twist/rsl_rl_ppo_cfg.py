# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.shooting_stability.rsl_rl_ppo_cfg import (
    DeeproboticsQ25ShootingStabilityPpoCfg,
)


@configclass
class DeeproboticsQ25ShootingTwistPpoCfg(DeeproboticsQ25ShootingStabilityPpoCfg):
    """靶不正对项目：独立日志目录。"""

    experiment_name = "deeprobotics_q25_shooting_twist"

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""射击项目：从瞄准成功姿态起步，只学后座力下保持指向。

课程先只用容易姿态把后座从 2 N 加到 22 N，再加入难姿态并从 2 N 重新加。
初始关节角和上一拍动作来自瞄准姿态库，不使用 URDF 默认站姿。
"""

from __future__ import annotations

from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
    SHOOTING_SHOOT_MAX_STAGE,
    SHOOTING_SHOOT_START_STAGE,
)
from robot_lab.tasks.manager_based.locomotion.shooting_stability.shooting_stability_env_cfg import (
    Q25ShootingStabilityEnvCfg,
)


@configclass
class Q25ShootingShootEnvCfg(Q25ShootingStabilityEnvCfg):
    """Q25 射击：容易姿态后座 2→22 N，然后难姿态后座 2→22 N。"""

    shooting_use_shoot_curriculum: bool = True
    shooting_train_max_stage: int = SHOOTING_SHOOT_MAX_STAGE
    shooting_curriculum_start_stage: int = SHOOTING_SHOOT_START_STAGE
    shooting_curriculum_min_stage: int = SHOOTING_SHOOT_START_STAGE

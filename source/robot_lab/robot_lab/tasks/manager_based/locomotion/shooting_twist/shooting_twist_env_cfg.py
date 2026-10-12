# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""项目2「靶不正对」环境：靶偏置，四足足端不动、仅靠扭转身体来瞄准并射击。

课程走阶段 14–30（足端锚定扭身 → 扭身瞄准 → 后座力 0→40 N 递增），
复用 shooting_stability 的场景/奖励/课程逻辑，仅把课程区间限制在阶段 14 起。
默认从 velocity 直训（方案 A，不继承靶正对项目的"冻住"先验）。
"""

from __future__ import annotations

from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
    SHOOTING_CURRICULUM_NUM_STAGES,
    SHOOTING_TWIST_START_STAGE,
)
from robot_lab.tasks.manager_based.locomotion.shooting_stability.shooting_stability_env_cfg import (
    Q25ShootingStabilityEnvCfg,
)


@configclass
class Q25ShootingTwistEnvCfg(Q25ShootingStabilityEnvCfg):
    """Q25 靶不正对：课程阶段 14–30，足端锚定、扭身瞄准，后座力递增至 40 N。"""

    shooting_train_max_stage: int = SHOOTING_CURRICULUM_NUM_STAGES
    shooting_curriculum_start_stage: int = SHOOTING_TWIST_START_STAGE
    shooting_curriculum_min_stage: int = SHOOTING_TWIST_START_STAGE

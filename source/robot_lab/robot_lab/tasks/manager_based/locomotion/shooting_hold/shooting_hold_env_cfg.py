# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""项目1「靶正对」环境：机身正对靶（0°/共转），无需扭转身体即可瞄准。

课程只走阶段 1–13（站稳 → 共转瞄准 → 后座力 0→22 N 递增），
复用 shooting_stability 的场景/奖励/课程逻辑，仅把课程上限收到阶段 13。
"""

from __future__ import annotations

from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
    SHOOTING_HOLD_MAX_STAGE,
)
from robot_lab.tasks.manager_based.locomotion.shooting_stability.shooting_stability_env_cfg import (
    Q25ShootingStabilityEnvCfg,
)


@configclass
class Q25ShootingHoldEnvCfg(Q25ShootingStabilityEnvCfg):
    """Q25 靶正对：课程阶段 1–13，机身正对/共转，后座力递增，无需扭身。"""

    shooting_train_max_stage: int = SHOOTING_HOLD_MAX_STAGE
    shooting_curriculum_start_stage: int = 1
    shooting_curriculum_min_stage: int = 1

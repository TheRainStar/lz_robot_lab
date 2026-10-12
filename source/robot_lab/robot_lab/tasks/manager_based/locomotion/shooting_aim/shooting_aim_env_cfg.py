# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""瞄准项目：无后座，只学站稳并对准。

使用独立的 7 阶段课程（正前方由宽到严，再把共转方位角收到 ±2.5°）。
后座力保持为 0。对准之后的抗后座由 shooting_shoot 单独训练。
"""

from __future__ import annotations

from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
    SHOOTING_AIM_MAX_STAGE,
)
from robot_lab.tasks.manager_based.locomotion.shooting_stability.shooting_stability_env_cfg import (
    Q25ShootingStabilityEnvCfg,
)


@configclass
class Q25ShootingAimEnvCfg(Q25ShootingStabilityEnvCfg):
    """Q25 瞄准：独立无后座课程，后座力为 0。"""

    shooting_use_aim_curriculum: bool = True
    shooting_train_max_stage: int = SHOOTING_AIM_MAX_STAGE
    shooting_curriculum_start_stage: int = 1
    shooting_curriculum_min_stage: int = 1

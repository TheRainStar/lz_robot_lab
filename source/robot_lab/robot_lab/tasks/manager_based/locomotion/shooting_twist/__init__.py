# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""项目2「靶不正对」四足射击：与 locomotion/velocity 平级。

靶偏置，四足足端不动、仅靠扭转身体来瞄准并射击；课程 = 扭身入门 → 后座力 0→40 N 递增。
默认从 velocity 直训（见 scripts/.../train_shooting_stability.py --project twist）。
"""

import gymnasium as gym

from . import rsl_rl_ppo_cfg

__all__ = ["Q25ShootingTwistEnvCfg"]

gym.register(
    id="RobotLab-Isaac-ShootingTwist-Deeprobotics-Q25-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.shooting_twist_env_cfg:Q25ShootingTwistEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:DeeproboticsQ25ShootingTwistPpoCfg",
    },
)

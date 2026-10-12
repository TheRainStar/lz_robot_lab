# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""项目1「靶正对」四足射击：与 locomotion/velocity 平级。

机身正对靶（0°/共转），无需扭转身体即可瞄准；课程 = 站稳 → 后座力 0→22 N 递增。
可从 velocity 迁移热启动（见 scripts/.../train_shooting_stability.py --project hold）。
"""

import gymnasium as gym

from . import rsl_rl_ppo_cfg

__all__ = ["Q25ShootingHoldEnvCfg"]

gym.register(
    id="RobotLab-Isaac-ShootingHold-Deeprobotics-Q25-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.shooting_hold_env_cfg:Q25ShootingHoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:DeeproboticsQ25ShootingHoldPpoCfg",
    },
)

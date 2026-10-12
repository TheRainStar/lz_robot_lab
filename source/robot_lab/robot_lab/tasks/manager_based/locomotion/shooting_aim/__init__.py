# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""瞄准项目：无后座，站稳并对准。部署时先跑这一份策略。"""

import gymnasium as gym

from . import rsl_rl_ppo_cfg

__all__ = ["Q25ShootingAimEnvCfg"]

gym.register(
    id="RobotLab-Isaac-ShootingAim-Deeprobotics-Q25-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.shooting_aim_env_cfg:Q25ShootingAimEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:DeeproboticsQ25ShootingAimPpoCfg",
    },
)

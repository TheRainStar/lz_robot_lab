# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""射击项目：已对准后抗后座。部署时在瞄准策略对准之后切换到这一份。"""

import gymnasium as gym

from . import rsl_rl_ppo_cfg

__all__ = ["Q25ShootingShootEnvCfg"]

gym.register(
    id="RobotLab-Isaac-ShootingShoot-Deeprobotics-Q25-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.shooting_shoot_env_cfg:Q25ShootingShootEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:DeeproboticsQ25ShootingShootPpoCfg",
    },
)

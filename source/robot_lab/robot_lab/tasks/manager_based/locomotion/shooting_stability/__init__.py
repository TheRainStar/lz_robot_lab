# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
四足射击稳定性训练环境。

目标：重置时正对靶心；周期性后座力下保持指向靶心（姿态稳定）。
主推配置：``Q25ShootingStabilityEnvCfg``（``Load_sh_Link`` + q20b-yuan-v2_load.urdf）。
详见同目录 ``README.md``。
"""

import gymnasium as gym

from . import rsl_rl_ppo_cfg

__all__ = ["Q20AShootingStabilityEnvCfg", "Q25ShootingStabilityEnvCfg"]

# 注册射击稳定性任务到 Gym 任务列表，支持通用 rsl_rl/train.py 调用
gym.register(
    id="RobotLab-Isaac-ShootingStability-Deeprobotics-Q20A-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.shooting_stability_env_cfg:Q20AShootingStabilityEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:DeeproboticsQ20AShootingStabilityPpoCfg",
    },
)

gym.register(
    id="RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.shooting_stability_env_cfg:Q25ShootingStabilityEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:DeeproboticsQ25ShootingStabilityPpoCfg",
        "rsl_rl_fast_cfg_entry_point": f"{__name__}.rsl_rl_ppo_cfg:DeeproboticsQ25ShootingStabilityPpoFastCfg",
    },
)

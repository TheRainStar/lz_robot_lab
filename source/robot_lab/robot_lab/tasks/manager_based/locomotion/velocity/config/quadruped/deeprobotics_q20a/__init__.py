# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym    # 导入 Gym 库，用于注册强化学习环境

from . import agents       # 导入 agents 模块，包含针对 Deeprobotics Q20A 的 PPO 训练器配置

##
# Register Gym environments.  每个环境都关联一个特定的环境配置和训练器配置，便于在训练时加载正确的设置。
##


# 注册平坦环境，使用 DeeproboticsQ20AFlatEnvCfg 和对应的 PPO 训练器配置
gym.register(
    id="RobotLab-Isaac-Velocity-Flat-Deeprobotics-Q20A-v0",    # 环境唯一名字（命令行里输入的就是它）= 你的项目名（RobotLab）-环境类型（Isaac-Velocity）-地形类型（Flat）-机器人型号（Deeprobotics-Q20A）-版本号（v0）  
    entry_point="isaaclab.envs:ManagerBasedRLEnv",             # 环境入口，指定使用 Isaac Lab 的 ManagerBasedRLEnv 作为环境的基础类
    disable_env_checker=True,                                  # 禁用 Gym 的环境检查器（因为 Isaac Lab 环境可能不完全符合 Gym 的接口规范，但仍然可以正常使用）
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:DeeproboticsQ20AFlatEnvCfg",     # 环境配置入口，指定使用当前模块下的 flat_env_cfg.py 中的 DeeproboticsQ20AFlatEnvCfg 作为环境配置
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsQ20AFlatPPORunnerCfg",    # RSL-RL 训练器配置入口，指定使用 agents 模块下的 rsl_rl_ppo_cfg.py 中的 DeeproboticsQ20AFlatPPORunnerCfg 作为 RSL-RL 训练器配置
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:DeeproboticsQ20AFlatTrainerCfg",     # CUSRL 训练器配置入口，指定使用 agents 模块下的 cusrl_ppo_cfg.py 中的 DeeproboticsQ20AFlatTrainerCfg 作为 CUSRL 训练器配置
    },
)

# 注册崎岖环境，使用 DeeproboticsQ20ARoughEnvCfg 和对应的 PPO 训练器配置
gym.register(
    id="RobotLab-Isaac-Velocity-Rough-Deeprobotics-Q20A-v0",   # 环境唯一名字
    entry_point="isaaclab.envs:ManagerBasedRLEnv",             # 环境入口，指定使用 Isaac Lab 的 ManagerBasedRLEnv 作为环境的基础类
    disable_env_checker=True,                                  # 禁用 Gym 的环境检查器（因为 Isaac Lab 环境可能不完全符合 Gym 的接口规范，但仍然可以正常使用）
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:DeeproboticsQ20ARoughEnvCfg",   # 环境配置入口，指定使用当前模块下的 rough_env_cfg.py 中的 DeeproboticsQ20ARoughEnvCfg 作为环境配置
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsQ20ARoughPPORunnerCfg",  # RSL-RL 训练器配置入口，指定使用 agents 模块下的 rsl_rl_ppo_cfg.py 中的 DeeproboticsQ20ARoughPPORunnerCfg 作为 RSL-RL 训练器配置
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:DeeproboticsQ20ARoughTrainerCfg",     # CUSRL 训练器配置入口，指定使用 agents 模块下的 cusrl_ppo_cfg.py 中的 DeeproboticsQ20ARoughTrainerCfg 作为 CUSRL 训练器配置
    },
)

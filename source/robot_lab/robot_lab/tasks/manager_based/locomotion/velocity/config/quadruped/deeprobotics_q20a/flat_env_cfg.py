# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass

from .rough_env_cfg import DeeproboticsQ20ARoughEnvCfg


@configclass
class DeeproboticsQ20AFlatEnvCfg(DeeproboticsQ20ARoughEnvCfg):     # 平坦环境配置，继承自崎岖环境配置并进行针对性修改
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # override rewards
        self.rewards.base_height_l2.params["sensor_cfg"] = None       # 平坦环境不需要基于高度的奖励，因此将其传感器配置设为 None 来禁用该奖励
        # change terrain to flat                                      # 平坦环境的地形类型设置为 "plane"，并且不使用任何地形生成器（因为平坦地形不需要随机生成）
        self.scene.terrain.terrain_type = "plane"                     # 将地形类型设置为平面
        self.scene.terrain.terrain_generator = None                   # 不使用任何地形生成器，因为平坦地形不需要随机生成
        # no height scan                                              # 平坦环境不需要高度扫描，因此将相关配置设为 None 来禁用高度扫描
        self.scene.height_scanner = None                              # 禁用场景中的高度扫描器
        self.observations.policy.height_scan = None                   # 禁用 policy 的 height_scan 观测
        self.observations.critic.height_scan = None                   # 禁用 critic 的 height_scan 观测
        # no terrain curriculum                                       # 平坦环境不需要地形课程，因此将课程设置中的 terrain_levels 设为 None 来禁用地形课程
        self.curriculum.terrain_levels = None                         # 禁用地形课程

        # If the weight of rewards is 0, set rewards to None          # 如果奖励的权重为0，则将奖励本身设为 None 来完全禁用该奖励，避免不必要的计算和潜在的数值问题
        if self.__class__.__name__ == "DeeproboticsQ20AFlatEnvCfg":   # 只有在平坦环境配置中才执行这个检查和禁用，因为崎岖环境可能仍然需要某些奖励
            self.disable_zero_weight_rewards()                        # 调用父类中定义的方法来检查所有奖励的权重，如果发现有奖励的权重为0，则将该奖励设为 None 来禁用它

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import TargetRangeEnvCfg
from robot_lab.assets.deeprobotics import DEEPROBOTICS_Q20A_CFG


@configclass
class DeeproboticsQ20ATargetRangeEnvCfg(TargetRangeEnvCfg):
    """Deeprobotics Q20A 靶场训练环境 + 子弹轨迹可视化。

    继承基础 TargetRangeEnvCfg 的平坦场景和靶场设置，仅设置机器人特定资产。
    添加了一条从机器人指向前方的射线来表示子弹轨迹。
    """

    def __post_init__(self):
        super().__post_init__()

        # 机器人资产设置为 Deeprobotics Q20A
        self.scene.robot = DEEPROBOTICS_Q20A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

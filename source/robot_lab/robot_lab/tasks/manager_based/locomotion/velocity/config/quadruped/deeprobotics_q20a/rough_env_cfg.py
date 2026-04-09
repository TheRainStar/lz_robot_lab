# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# 崎岖环境配置，适用于 Deeprobotics Q20A 四足机器人在崎岖地形上的速度跟踪任务。
# 该配置继承自通用的 LocomotionVelocityRoughEnvCfg，并针对 Deeprobotics Q20A 机器人进行了定制化设置，包括场景配置、观测配置、动作配置、奖励设计、事件设置、终止条件和课程设置等。
from isaaclab.utils import configclass   # 导入配置类装饰器，用于定义配置类。

from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg   # 导入父类配置。

##
# Pre-defined configs
##
from robot_lab.assets.deeprobotics import DEEPROBOTICS_Q20A_CFG  # isort: skip   # 导入机器人资产配置。


@configclass
class DeeproboticsQ20ARoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    base_link_name = "TORSO"            # 机器人基座链接名称。
    foot_link_name = ".*_FOOT"          # 脚部链接名称（正则表达式匹配所有脚部）。
    # fmt: off
    joint_names = [          # 列出12个关节名称（前左、右腿和后左、右腿的HipX、HipY、Knee关节），用于控制机器人运动。
        "FL_HipX_joint", "FL_HipY_joint", "FL_Knee_joint",
        "FR_HipX_joint", "FR_HipY_joint", "FR_Knee_joint",
        "HL_HipX_joint", "HL_HipY_joint", "HL_Knee_joint",
        "HR_HipX_joint", "HR_HipY_joint", "HR_Knee_joint",
    ]
    # fmt: on

    def __post_init__(self):
        # 调用父类的初始化方法，确保继承的配置被正确设置
        super().__post_init__()

        # ------------------------------Sence------------------------------
        # 配置场景中的机器人和传感器
        self.scene.robot = DEEPROBOTICS_Q20A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name

        # ------------------------------Observations------------------------------
        # 配置观测值，用于强化学习代理的输入，包括速度、关节状态等
        self.observations.policy.base_lin_vel.scale = 2.0
        self.observations.policy.base_ang_vel.scale = 0.25
        self.observations.policy.joint_pos.scale = 1.0
        self.observations.policy.joint_vel.scale = 0.05
        self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        # ------------------------------Actions------------------------------
        # 配置动作空间，定义关节位置控制的缩放和裁剪范围
        # reduce action scale
        self.actions.joint_pos.scale = {".*_HipX_joint": 0.125, "^(?!.*_HipX_joint).*": 0.25}
        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_pos.joint_names = self.joint_names

        # ------------------------------Events------------------------------
        # 配置随机事件，用于增加训练的多样性，如随机重置姿势、质量等
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (0.0, 0.2),
                "roll": (-3.14, 3.14),
                "pitch": (-3.14, 3.14),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        }
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]

        # ------------------------------Rewards------------------------------
        # 配置奖励函数，用于引导强化学习代理的行为
        # General
        self.rewards.is_terminated.weight = 0  # 禁用终止奖励

        # Root penalties - 惩罚根部（基座）的不稳定运动
        self.rewards.lin_vel_z_l2.weight = -2.0  # 惩罚Z轴线性速度偏差
        self.rewards.ang_vel_xy_l2.weight = -0.05  # 惩罚XY角速度
        self.rewards.flat_orientation_l2.weight = 0  # 禁用平坦方向惩罚
        self.rewards.base_height_l2.weight = 0  # 禁用基座高度惩罚
        self.rewards.base_height_l2.params["target_height"] = 0.35
        self.rewards.base_height_l2.params["asset_cfg"].body_names = [self.base_link_name]
        self.rewards.body_lin_acc_l2.weight = 0  # 禁用线性加速度惩罚
        self.rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [self.base_link_name]

        # Joint penalties - 惩罚关节的不稳定或过度使用
        self.rewards.joint_torques_l2.weight = -2.5e-5  # 惩罚关节扭矩
        self.rewards.joint_vel_l2.weight = 0  # 禁用关节速度惩罚
        self.rewards.joint_acc_l2.weight = -2.5e-7  # 惩罚关节加速度
        # self.rewards.create_joint_deviation_l1_rewterm("joint_deviation_hip_l1", -0.2, [".*_hip_joint"])
        self.rewards.joint_pos_limits.weight = -5.0  # 惩罚关节位置超出限制
        self.rewards.joint_vel_limits.weight = 0  # 禁用关节速度限制惩罚
        self.rewards.joint_power.weight = -2e-5  # 惩罚关节功率消耗
        self.rewards.stand_still.weight = -2.0  # 惩罚静止状态
        self.rewards.joint_pos_penalty.weight = -1.0  # 惩罚关节位置偏差
        self.rewards.joint_mirror.weight = -0.05  # 惩罚关节对称性偏差
        self.rewards.joint_mirror.params["mirror_joints"] = [
            ["FL_(HipX|HipY|Knee).*", "HR_(HipX|HipY|Knee).*"],
            ["FR_(HipX|HipY|Knee).*", "HL_(HipX|HipY|Knee).*"],
        ]

        # Action penalties - 惩罚动作变化过大
        self.rewards.action_rate_l2.weight = -0.01  # 惩罚动作变化率

        # Contact sensor - 惩罚不期望的接触
        self.rewards.undesired_contacts.weight = -1.0  # 惩罚非脚部接触
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{self.foot_link_name}).*"]
        self.rewards.contact_forces.weight = -1.5e-4  # 惩罚脚部接触力
        self.rewards.contact_forces.params["sensor_cfg"].body_names = [self.foot_link_name]

        # Velocity-tracking rewards - 奖励跟踪速度命令
        self.rewards.track_lin_vel_xy_exp.weight = 3.0  # 奖励跟踪XY线性速度
        self.rewards.track_ang_vel_z_exp.weight = 1.5  # 奖励跟踪Z角速度

        # Others - 其他奖励项（部分禁用）
        self.rewards.feet_air_time.weight = 0  # 禁用脚部空中时间奖励
        self.rewards.feet_air_time.params["threshold"] = 0.5
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact.weight = 0  # 禁用脚部接触奖励
        self.rewards.feet_contact.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact_without_cmd.weight = 0.1  # 奖励无命令时的脚部接触
        self.rewards.feet_contact_without_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_stumble.weight = 0  # 禁用脚部绊倒惩罚
        self.rewards.feet_stumble.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.weight = 0  # 禁用脚部滑动惩罚
        self.rewards.feet_slide.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height.weight = 0  # 禁用脚部高度奖励
        self.rewards.feet_height.params["target_height"] = 0.05
        self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height_body.weight = 0  # 禁用脚部相对于身体高度奖励
        self.rewards.feet_height_body.params["target_height"] = -0.25
        self.rewards.feet_height_body.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_gait.weight = 0  # 禁用步态同步奖励
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (("FL_FOOT", "HR_FOOT"), ("FR_FOOT", "HL_FOOT"))
        self.rewards.upward.weight = 1.0  # 奖励机器人保持向上姿态

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "DeeproboticsQ20ARoughEnvCfg":
            self.disable_zero_weight_rewards()

        # ------------------------------Terminations------------------------------
        # self.terminations.illegal_contact.params["sensor_cfg"].body_names = [self.base_link_name]
        self.terminations.illegal_contact = None

        # ------------------------------Curriculums------------------------------
        # self.curriculum.command_levels_lin_vel.params["range_multiplier"] = (0.2, 1.0)
        # self.curriculum.command_levels_ang_vel.params["range_multiplier"] = (0.2, 1.0)
        self.curriculum.command_levels_lin_vel = None
        self.curriculum.command_levels_ang_vel = None

        # ------------------------------Commands------------------------------
        # self.commands.base_velocity.ranges.lin_vel_x = (-1.5, 1.5)
        # self.commands.base_velocity.ranges.lin_vel_y = (-0.8, 0.8)
        # self.commands.base_velocity.ranges.ang_vel_z = (-1.5, 1.5)

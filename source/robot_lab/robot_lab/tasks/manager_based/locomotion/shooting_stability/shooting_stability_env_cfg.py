# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

# 导入本地 shooting_stability mdp 模块
try:
    from robot_lab.tasks.manager_based.locomotion.shooting_stability import mdp as shooting_mdp
except ImportError:
    import sys
    import os

    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    import mdp as shooting_mdp

# 【新增】导入Q20A机器人配置和射击系统配置
from robot_lab.assets.deeprobotics import (
    DEEPROBOTICS_Q20A_CFG,
    DEEPROBOTICS_Q25_CFG,
    Q20AGunMuzzleCfg,
    Q25LoadShGunCfg,
)
import robot_lab.tasks.manager_based.locomotion.velocity.mdp as velocity_mdp

from robot_lab.tasks.manager_based.locomotion.shooting_stability import curriculums as shooting_curriculums
from robot_lab.tasks.manager_based.locomotion.shooting_stability.performance import (
    apply_training_runtime_optimizations,
)
from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
    Q25_ACTION_RATE_L2_WEIGHT,
    Q25_ANG_VEL_XY_L2_WEIGHT,
    Q25_BODY_LIN_ACC_L2_WEIGHT,
    Q25_CONTACT_FORCES_WEIGHT,
    Q25_JOINT_ACC_L2_WEIGHT,
    Q25_JOINT_POWER_WEIGHT,
    Q25_JOINT_TORQUES_L2_WEIGHT,
    Q25_JOINT_VEL_L2_WEIGHT,
    SHOOTING_CURRICULUM_NUM_STAGES,
    SHOOTING_FINETUNE_MIN_STAGE,
    SHOOTING_FINETUNE_START_STAGE,
    SHOOTING_MAIN_TRAIN_MAX_STAGE,
    TARGET_BOARD_SIZE_M,
    RECOIL_FORCE_RANGE_N,
    RECOIL_INTERVAL_S,
    RESET_STAND_HEIGHT_Q20A,
    RESET_STAND_HEIGHT_Q25,
    RESET_YAW_RANGE,
    TARGET_DISTANCE_M,
    TARGET_DISTANCE_RANGE_M,
    TARGET_HEIGHT_M,
)

##
# 【修改】靶场场景配置
##
@configclass
class TargetRangeSceneCfg(InteractiveSceneCfg):
    """Q20A射击靶场场景配置"""

    # 地面配置（平坦靶场，PhysX 无限平面 + Nucleus 材质）
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    # 【修改】绑定Q20A机器人配置
    robot: ArticulationCfg = DEEPROBOTICS_Q20A_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")



    # 【新增】枪口射线传感器（核心：计算瞄准误差）
    muzzle_ray_caster: RayCasterCfg = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/GUN_MUZZLE",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
        ray_alignment="base",
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            focal_length=20.0,
            horizontal_aperture=0.1,
            height=1,
            width=1,  # 单根射线指向正前方
        ),
        debug_vis=False,  # 调试时打开，显示射线
        mesh_prim_paths=["{ENV_REGEX_NS}/Target"],  # 正确参数：mesh_prim_paths（列表）
    )

    # 接触传感器（保留用于安全检测）
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)

    # 目标板：使用 RigidObjectCfg 以支持向量化 reset/write_root_pose（AssetBaseCfg 在 num_envs>>1 时会索引越界）
    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Target",
        spawn=sim_utils.CuboidCfg(
            size=TARGET_BOARD_SIZE_M,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), metallic=0.5),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                kinematic_enabled=True,
            ),
            # 10 mm 靶板不能用 PhysX 默认 contact_offset（~20 mm），否则多环境 clone 会在 USD GetPrimAtPath 处崩溃
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=False,
                contact_offset=0.001,
                rest_offset=0.0005,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(TARGET_DISTANCE_M, 0.0, TARGET_HEIGHT_M)),
    )

    # 子弹轨迹可视化（保留）
    bullet_trajectory = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/GUN_MUZZLE/BulletTrajectory",
        spawn=sim_utils.CuboidCfg(
            size=(100.0, 0.015, 0.015),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), metallic=1.0, roughness=0.0),
            rigid_props=None,
            collision_props=None,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(50.0, 0.0, 0.0)),
    )

    # 灯光配置
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


##
# 【修改】MDP配置（射击任务专属）
##
@configclass
class CommandsCfg:
    """命令配置：固定站立、尽量不移动"""
    base_velocity = shooting_mdp.UniformThresholdVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=1.0,  # 始终保持静止射击
        rel_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.0,
        debug_vis=False,
        ranges=shooting_mdp.UniformThresholdVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0),  # 始终保持零平移速度
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
            heading=(0.0, 0.0),
        ),
    )


@configclass
class ActionsCfg:
    """动作配置：关节位置控制（较小 scale 减少足端高频抖动）"""
    joint_pos = shooting_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*_HipX_joint", ".*_HipY_joint", ".*_Knee_joint"],
        scale=0.25,
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class ObservationsCfg:
    """观测配置（射击任务专属）"""

    @configclass
    class PolicyCfg(ObsGroup):
        """策略网络观测"""
        # 基础运动观测
        base_lin_vel = ObsTerm(func=shooting_mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=shooting_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=shooting_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=shooting_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=shooting_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=shooting_mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=shooting_mdp.last_action)

        # 【新增】射击任务专属观测
        muzzle_aim_error = ObsTerm(
            func=shooting_mdp.muzzle_aim_error,
            params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "GUN_MUZZLE"},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        shooting_countdown = ObsTerm(
            func=shooting_mdp.shooting_countdown,  # 需在mdp.py中实现该函数
            clip=(-1.0, 1.0),
        )
        target_azimuth = ObsTerm(func=shooting_mdp.target_azimuth_obs)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """价值网络观测（与策略一致）"""
        base_lin_vel = ObsTerm(func=shooting_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=shooting_mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=shooting_mdp.projected_gravity)
        velocity_commands = ObsTerm(func=shooting_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=shooting_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=shooting_mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        last_action = ObsTerm(func=shooting_mdp.last_action)
        muzzle_aim_error = ObsTerm(
            func=shooting_mdp.muzzle_aim_error,
            params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "GUN_MUZZLE"},
        )
        shooting_countdown = ObsTerm(func=shooting_mdp.shooting_countdown, clip=(-1.0, 1.0))
        target_azimuth = ObsTerm(func=shooting_mdp.target_azimuth_obs)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """事件配置（核心：后坐力触发）"""
    # 启动事件
    randomize_rigid_body_material = EventTerm(
        func=shooting_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 0.8),
            "restitution_range": (0.0, 0.2),
            "num_buckets": 64,
        },
    )
    randomize_actuator_gains = EventTerm(
        func=shooting_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "stiffness_distribution_params": (0.75, 1.25),
            "damping_distribution_params": (0.75, 1.25),
            "operation": "scale",
        },
    )

    # 重置：四足站立，机头 + 枪口射线正对靶心
    reset_base = EventTerm(
        func=shooting_mdp.reset_shooting_ready_state,
        mode="reset",
        params={
            "target_distance_range": TARGET_DISTANCE_RANGE_M,
            "target_height": TARGET_HEIGHT_M,
            "yaw_range": RESET_YAW_RANGE,
            "stand_height": RESET_STAND_HEIGHT_Q20A,
        },
    )

    # 周期性后座力（固定 80 ms 间隔，见 RECOIL_INTERVAL_S）
    trigger_shooting_recoil = EventTerm(
        func=shooting_mdp.apply_periodic_recoil_force,
        mode="interval",
        interval_range_s=RECOIL_INTERVAL_S,
        params={
            "gun_cfg": Q20AGunMuzzleCfg,
            "force_range": RECOIL_FORCE_RANGE_N,
        },
    )


@configclass
class RewardsCfg:
    """射击稳定性奖励：瞄准/抗后座力 + velocity 式站稳正则（见 Q25RewardsCfg）。"""

    is_terminated = RewTerm(func=shooting_mdp.is_terminated, weight=-50.0)

    # --- 射击核心 ---
    aim_alignment_exp = RewTerm(
        func=shooting_mdp.aim_alignment_exp,
        weight=18.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "GUN_MUZZLE", "std": 0.15},
    )
    recoil_aim_retention = RewTerm(
        func=shooting_mdp.recoil_aim_retention,
        weight=25.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "GUN_MUZZLE", "aim_std": 0.08},
    )
    recoil_posture_stability = RewTerm(
        func=shooting_mdp.recoil_posture_stability,
        weight=12.0,
        params={"ang_vel_std": 0.25, "attitude_std": 0.15},
    )
    muzzle_stability_at_shooting = RewTerm(
        func=shooting_mdp.muzzle_stability_at_shooting,
        weight=10.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "GUN_MUZZLE"},
    )
    muzzle_aim_accuracy = RewTerm(
        func=shooting_mdp.muzzle_aim_accuracy,
        weight=5.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "GUN_MUZZLE", "std": 0.15},
    )
    on_target_hit = RewTerm(
        func=shooting_mdp.on_target_hit,
        weight=0.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "GUN_MUZZLE"},
    )
    aim_lateral_miss_l2 = RewTerm(
        func=shooting_mdp.aim_lateral_miss_l2,
        weight=0.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "GUN_MUZZLE"},
    )
    root_yaw_hold_l2 = RewTerm(
        func=shooting_mdp.root_yaw_hold_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # --- velocity 式机体稳定（平坦靶场）---
    upward = RewTerm(func=shooting_mdp.upward, weight=1.5)
    flat_orientation_l2 = RewTerm(func=shooting_mdp.flat_orientation_l2, weight=-1.0)
    base_height_l2 = RewTerm(
        func=shooting_mdp.base_height_l2,
        weight=-4.0,
        params={"target_height": 0.5, "asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
    )
    body_lin_acc_l2 = RewTerm(
        func=shooting_mdp.body_lin_acc_l2,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
    )
    lin_vel_z_l2 = RewTerm(func=shooting_mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=shooting_mdp.ang_vel_xy_l2, weight=-0.5)

    # --- 零速命令：保持静止 ---
    track_lin_vel_xy_exp = RewTerm(
        func=shooting_mdp.track_lin_vel_xy_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z_exp = RewTerm(
        func=shooting_mdp.track_ang_vel_z_exp,
        weight=0.8,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    stand_still = RewTerm(
        func=shooting_mdp.stand_still,
        weight=-8.0,
        params={"command_name": "base_velocity", "command_threshold": 0.1},
    )
    joint_pos_penalty = RewTerm(
        func=shooting_mdp.joint_pos_penalty,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.1,
            "command_threshold": 0.1,
        },
    )

    # --- 四足接触（velocity 命名 + 射击专用）---
    feet_contact_without_cmd = RewTerm(
        func=shooting_mdp.feet_contact_without_cmd,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_FOOT"]),
        },
    )
    feet_planted_static = RewTerm(
        func=shooting_mdp.feet_planted_static,
        weight=25.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_FOOT"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_FOOT"]),
            "contact_force_threshold": 1.0,
            "foot_vel_std": 0.03,
        },
    )
    feet_slide = RewTerm(
        func=shooting_mdp.feet_slide,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_FOOT"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_FOOT"]),
        },
    )
    feet_slide_static = RewTerm(
        func=shooting_mdp.feet_slide_static_stance,
        weight=-4.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_FOOT"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_FOOT"]),
            "contact_force_threshold": 1.0,
        },
    )
    base_xy_drift_l2 = RewTerm(
        func=shooting_mdp.base_xy_drift_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    body_twist_planted = RewTerm(
        func=shooting_mdp.body_twist_planted,
        weight=0.0,
        params={
            "target_cfg": SceneEntityCfg("target"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_FOOT"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_FOOT"]),
            "aim_body_name": "GUN_MUZZLE",
            "yaw_std": 0.10,
            "foot_vel_std": 0.03,
            "base_vel_std": 0.08,
        },
    )
    body_twist_motion_planted = RewTerm(
        func=shooting_mdp.body_twist_motion_planted,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_FOOT"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_FOOT"]),
            "aim_body_name": "GUN_MUZZLE",
            "yaw_rate_std": 0.12,
            "yaw_rate_cap": 0.8,
            "foot_vel_std": 0.03,
            "base_vel_std": 0.08,
        },
    )
    body_twist_aim_planted = RewTerm(
        func=shooting_mdp.body_twist_aim_planted,
        weight=0.0,
        params={
            "target_cfg": SceneEntityCfg("target"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_FOOT"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_FOOT"]),
            "aim_body_name": "GUN_MUZZLE",
            "aim_std": 0.12,
            "foot_vel_std": 0.03,
            "base_vel_std": 0.08,
        },
    )
    feet_stumble = RewTerm(
        func=shooting_mdp.feet_stumble,
        weight=-0.2,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_FOOT"])},
    )
    feet_height_body = RewTerm(
        func=shooting_mdp.feet_height_body,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_FOOT"]),
            "tanh_mult": 2.0,
            "target_height": -0.25,
            "command_name": "base_velocity",
        },
    )
    feet_air_time_variance = RewTerm(
        func=shooting_mdp.feet_air_time_variance_penalty,
        weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_FOOT"])},
    )
    undesired_contacts = RewTerm(
        func=shooting_mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[r"^(?!.*_FOOT).*"]),
            "threshold": 1.0,
        },
    )
    contact_forces = RewTerm(
        func=shooting_mdp.contact_forces,
        weight=-1.5e-4,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_FOOT"]),
            "threshold": 100.0,
        },
    )

    # --- 关节 / 动作正则（对齐 velocity Q25）---
    joint_torques_l2 = RewTerm(
        func=shooting_mdp.joint_torques_l2,
        weight=-2.5e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_vel_l2 = RewTerm(
        func=shooting_mdp.joint_vel_l2,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_acc_l2 = RewTerm(
        func=shooting_mdp.joint_acc_l2,
        weight=-1e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_power = RewTerm(
        func=shooting_mdp.joint_power,
        weight=-2e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_pos_limits = RewTerm(
        func=shooting_mdp.joint_pos_limits,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_mirror = RewTerm(
        func=shooting_mdp.joint_mirror,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mirror_joints": [["FR.*", "RL.*"], ["FL.*", "RR.*"]],
        },
    )
    action_sync = RewTerm(
        func=shooting_mdp.action_sync,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "joint_groups": [
                ["FR_hip_joint", "FL_hip_joint", "RL_hip_joint", "RR_hip_joint"],
                ["FR_thigh_joint", "FL_thigh_joint", "RL_thigh_joint", "RR_thigh_joint"],
                ["FR_calf_joint", "FL_calf_joint", "RL_calf_joint", "RR_calf_joint"],
            ],
        },
    )
    action_rate_l2 = RewTerm(func=shooting_mdp.action_rate_l2, weight=-0.15)


@configclass
class TerminationsCfg:
    """终止条件配置"""
    time_out = DoneTerm(func=shooting_mdp.time_out, time_out=True)
    base_fall = DoneTerm(
        func=shooting_mdp.root_height_below_minimum,
        params={"asset_cfg": SceneEntityCfg("robot"), "minimum_height": 0.38},
        time_out=True,
    )
    illegal_contact = DoneTerm(
        func=shooting_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[r"^(?!.*_foot).*"]),
            "threshold": 1.0,
        },
    )


@configclass
class ShootingStabilityCurriculumCfg:
    """多阶段射击课程：无后座力站稳瞄准 → 后座力逐级加大。"""

    progressive_shooting = CurrTerm(
        func=shooting_curriculums.shooting_progressive_curriculum,
        params={},
    )


##
# 【修改】主环境配置
##
@configclass
class Q20AShootingStabilityEnvCfg(ManagerBasedRLEnvCfg):
    """Q20A射击稳定性训练环境主配置"""
    scene: TargetRangeSceneCfg = TargetRangeSceneCfg(num_envs=4096, env_spacing=2.5)
    
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: ShootingStabilityCurriculumCfg = ShootingStabilityCurriculumCfg()

    def __post_init__(self):
        # 基础设置
        self.decimation = 4
        self.episode_length_s = 30.0
        # 仿真设置
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # 传感器更新频率
        apply_training_runtime_optimizations(self)


##
# Q25 / q20b-yuan-v2_load：后坐力与射线附着在 Load_sh_Link
##
@configclass
class TargetRangeSceneQ25Cfg(InteractiveSceneCfg):
    """Q25 射击靶场场景（q20b-yuan-v2_load.urdf）"""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    # merge_fixed_joints=True：与 2026-06-02 成功训练一致，避免额外刚体导致站立不稳
    robot: ArticulationCfg = DEEPROBOTICS_Q25_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    muzzle_ray_caster: RayCasterCfg = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Load_sh_Link",
        offset=RayCasterCfg.OffsetCfg(pos=Q25LoadShGunCfg.muzzle_pos_local),
        ray_alignment="base",
        pattern_cfg=patterns.GridPatternCfg(
            resolution=0.001,
            size=(0.0, 0.0),
            direction=(1.0, 0.0, 0.0),
        ),
        debug_vis=False,
        mesh_prim_paths=["{ENV_REGEX_NS}/Target"],
    )

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)

    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Target",
        spawn=sim_utils.CuboidCfg(
            size=TARGET_BOARD_SIZE_M,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), metallic=0.5),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                kinematic_enabled=True,
            ),
            # 10 mm 靶板不能用 PhysX 默认 contact_offset（~20 mm），否则多环境 clone 会在 USD GetPrimAtPath 处崩溃
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=False,
                contact_offset=0.001,
                rest_offset=0.0005,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(TARGET_DISTANCE_M, 0.0, TARGET_HEIGHT_M)),
    )

    bullet_trajectory = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Load_sh_Link/BulletTrajectory",
        spawn=sim_utils.CuboidCfg(
            size=(100.0, 0.015, 0.015),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), metallic=1.0, roughness=0.0),
            rigid_props=None,
            collision_props=None,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(
                Q25LoadShGunCfg.muzzle_pos_local[0] + 50.0,
                Q25LoadShGunCfg.muzzle_pos_local[1],
                Q25LoadShGunCfg.muzzle_pos_local[2],
            )
        ),
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class Q25ActionsCfg(ActionsCfg):
    """Q25 关节动作（对齐 velocity/Q25，减小髋部幅度抑制大力矩探索）"""

    joint_pos = shooting_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
        scale={".*_hip_joint": 0.125, "^(?!.*_hip_joint).*": 0.25},
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class Q25EventCfg(EventCfg):
    """Q25 事件：后坐力施加在 Load_sh_Link，重置高度适配 Q25"""

    # 静止射击：不随机化 PD，避免站立不稳
    randomize_actuator_gains = None

    reset_base = EventTerm(
        func=shooting_mdp.reset_shooting_ready_state,
        mode="reset",
        params={
            "target_distance_range": TARGET_DISTANCE_RANGE_M,
            "target_height": TARGET_HEIGHT_M,
            "yaw_range": RESET_YAW_RANGE,
            "stand_height": RESET_STAND_HEIGHT_Q25,
        },
    )

    # 瞄准课程的水平小扰动（0.2 s）。射击等项目里 shooting_probe_enabled 为假，函数直接返回。
    trigger_stability_probe = EventTerm(
        func=shooting_mdp.apply_stability_probe,
        mode="interval",
        interval_range_s=(0.2, 0.2),
        params={"body_name": "base_link"},
    )

    # 周期性后座力（固定 80 ms 间隔，见 RECOIL_INTERVAL_S）
    trigger_shooting_recoil = EventTerm(
        func=shooting_mdp.apply_periodic_recoil_force,
        mode="interval",
        interval_range_s=RECOIL_INTERVAL_S,
        params={
            "gun_cfg": Q25LoadShGunCfg,
            "force_range": RECOIL_FORCE_RANGE_N,
        },
    )


@configclass
class Q25RewardsCfg(RewardsCfg):
    """Q25：Load_sh_Link 命中靶板 + velocity/Q25 站稳正则。"""

    on_target_hit = RewTerm(
        func=shooting_mdp.on_target_hit,
        weight=0.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "Load_sh_Link"},
    )
    ballistic_board_hit = RewTerm(
        func=shooting_mdp.ballistic_board_hit,
        weight=0.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "Load_sh_Link"},
    )
    ballistic_aim_exp = RewTerm(
        func=shooting_mdp.ballistic_aim_exp,
        weight=0.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "Load_sh_Link", "std": 0.75},
    )
    aim_lateral_miss_l2 = RewTerm(
        func=shooting_mdp.aim_lateral_miss_l2,
        weight=0.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "Load_sh_Link"},
    )
    root_yaw_hold_l2 = RewTerm(
        func=shooting_mdp.root_yaw_hold_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    aim_alignment_exp = RewTerm(
        func=shooting_mdp.aim_alignment_exp,
        weight=18.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "Load_sh_Link", "std": 0.12},
    )
    recoil_aim_retention = RewTerm(
        func=shooting_mdp.recoil_aim_retention,
        weight=25.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "Load_sh_Link", "aim_std": 0.08},
    )
    muzzle_stability_at_shooting = RewTerm(
        func=shooting_mdp.muzzle_stability_at_shooting,
        weight=10.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "Load_sh_Link"},
    )
    muzzle_aim_accuracy = RewTerm(
        func=shooting_mdp.muzzle_aim_accuracy,
        weight=5.0,
        params={"target_cfg": SceneEntityCfg("target"), "aim_body_name": "Load_sh_Link", "std": 0.10},
    )
    base_height_l2 = RewTerm(
        func=shooting_mdp.base_height_l2,
        weight=-4.0,
        params={"target_height": RESET_STAND_HEIGHT_Q25, "asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
    )
    feet_contact_without_cmd = RewTerm(
        func=shooting_mdp.feet_contact_without_cmd,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]),
        },
    )
    feet_planted_static = RewTerm(
        func=shooting_mdp.feet_planted_static,
        weight=28.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_foot"]),
            "contact_force_threshold": 1.0,
            "foot_vel_std": 0.03,
        },
    )
    feet_slide = RewTerm(
        func=shooting_mdp.feet_slide,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_foot"]),
        },
    )
    feet_slide_static = RewTerm(
        func=shooting_mdp.feet_slide_static_stance,
        weight=-4.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_foot"]),
            "contact_force_threshold": 1.0,
        },
    )
    base_xy_drift_l2 = RewTerm(
        func=shooting_mdp.base_xy_drift_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    body_twist_planted = RewTerm(
        func=shooting_mdp.body_twist_planted,
        weight=0.0,
        params={
            "target_cfg": SceneEntityCfg("target"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_foot"]),
            "aim_body_name": "Load_sh_Link",
            "yaw_std": 0.10,
            "foot_vel_std": 0.03,
            "base_vel_std": 0.08,
        },
    )
    body_twist_motion_planted = RewTerm(
        func=shooting_mdp.body_twist_motion_planted,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_foot"]),
            "aim_body_name": "Load_sh_Link",
            "yaw_rate_std": 0.12,
            "yaw_rate_cap": 0.8,
            "foot_vel_std": 0.03,
            "base_vel_std": 0.08,
        },
    )
    body_twist_aim_planted = RewTerm(
        func=shooting_mdp.body_twist_aim_planted,
        weight=0.0,
        params={
            "target_cfg": SceneEntityCfg("target"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_foot"]),
            "aim_body_name": "Load_sh_Link",
            "aim_std": 0.08,
            "foot_vel_std": 0.03,
            "base_vel_std": 0.08,
        },
    )
    feet_stumble = RewTerm(
        func=shooting_mdp.feet_stumble,
        weight=-0.2,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"])},
    )
    feet_height_body = RewTerm(
        func=shooting_mdp.feet_height_body,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_foot"]),
            "tanh_mult": 2.0,
            "target_height": -0.25,
            "command_name": "base_velocity",
        },
    )
    feet_air_time_variance = RewTerm(
        func=shooting_mdp.feet_air_time_variance_penalty,
        weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"])},
    )
    undesired_contacts = RewTerm(
        func=shooting_mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[r"^(?!.*_foot).*"]),
            "threshold": 1.0,
        },
    )
    contact_forces = RewTerm(
        func=shooting_mdp.contact_forces,
        weight=Q25_CONTACT_FORCES_WEIGHT,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]),
            "threshold": 100.0,
        },
    )
    joint_torques_l2 = RewTerm(
        func=shooting_mdp.joint_torques_l2,
        weight=Q25_JOINT_TORQUES_L2_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_power = RewTerm(
        func=shooting_mdp.joint_power,
        weight=Q25_JOINT_POWER_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    joint_mirror = RewTerm(
        func=shooting_mdp.joint_mirror,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mirror_joints": [
                ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
                ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
            ],
        },
    )
    stand_still = RewTerm(
        func=shooting_mdp.stand_still,
        weight=-8.0,
        params={"command_name": "base_velocity", "command_threshold": 0.1},
    )
    joint_pos_penalty = RewTerm(
        func=shooting_mdp.joint_pos_penalty,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.1,
            "command_threshold": 0.1,
        },
    )
    joint_vel_l2 = RewTerm(
        func=shooting_mdp.joint_vel_l2,
        weight=Q25_JOINT_VEL_L2_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    action_rate_l2 = RewTerm(func=shooting_mdp.action_rate_l2, weight=Q25_ACTION_RATE_L2_WEIGHT)
    joint_acc_l2 = RewTerm(
        func=shooting_mdp.joint_acc_l2,
        weight=Q25_JOINT_ACC_L2_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )


@configclass
class Q25ShootingStabilityEnvCfg(ManagerBasedRLEnvCfg):
    """Q25（q20b-yuan-v2_load）射击稳定性训练环境"""

    # 主训练默认走完全部课程阶段；--finetune_active_aim 可从阶段 15 checkpoint 续训
    shooting_train_max_stage: int = SHOOTING_MAIN_TRAIN_MAX_STAGE
    shooting_curriculum_start_stage: int = 1
    shooting_curriculum_min_stage: int = 1

    scene: TargetRangeSceneQ25Cfg = TargetRangeSceneQ25Cfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: Q25ActionsCfg = Q25ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: Q25RewardsCfg = Q25RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: Q25EventCfg = Q25EventCfg()
    curriculum: ShootingStabilityCurriculumCfg = ShootingStabilityCurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 30.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        apply_training_runtime_optimizations(self)
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.velocity_pretrain import (
            apply_q25_shooting_obs_scales_aligned_with_velocity,
        )

        apply_q25_shooting_obs_scales_aligned_with_velocity(self)
        self.rewards.is_terminated.weight = 0
        self.terminations.base_fall.params["minimum_height"] = 0.32
        # 与 velocity/Q25 一致：大腿触地时不立即终止（仍由 undesired_contacts 惩罚）
        self.terminations.illegal_contact = None
        self.rewards.joint_pos_penalty.func = shooting_mdp.shooting_joint_pos_penalty
        self.rewards.joint_pos_penalty.weight = -1.0
        self.rewards.joint_pos_penalty.params["stand_still_scale"] = 1.0
        self.rewards.stand_still.weight = -2.0
        # 对齐 velocity/deeprobotics_q25/rough_env_cfg.py 的机体与关节正则
        self.rewards.body_lin_acc_l2.weight = Q25_BODY_LIN_ACC_L2_WEIGHT
        self.rewards.ang_vel_xy_l2.weight = Q25_ANG_VEL_XY_L2_WEIGHT
        self.rewards.joint_vel_l2.weight = Q25_JOINT_VEL_L2_WEIGHT
        self.rewards.action_rate_l2.weight = Q25_ACTION_RATE_L2_WEIGHT
        self.rewards.joint_torques_l2.weight = Q25_JOINT_TORQUES_L2_WEIGHT
        self.rewards.joint_power.weight = Q25_JOINT_POWER_WEIGHT
        self.rewards.joint_acc_l2.weight = Q25_JOINT_ACC_L2_WEIGHT
        self.rewards.contact_forces.weight = Q25_CONTACT_FORCES_WEIGHT
        for group_name in ("policy", "critic"):
            getattr(self.observations, group_name).muzzle_aim_error.params["aim_body_name"] = "Load_sh_Link"
        for reward_name in (
            "feet_contact_without_cmd",
            "feet_planted_static",
            "feet_slide_static",
            "body_twist_planted",
            "body_twist_motion_planted",
            "body_twist_aim_planted",
            "feet_slide",
            "feet_stumble",
            "feet_height_body",
            "feet_air_time_variance",
            "contact_forces",
        ):
            reward_term = getattr(self.rewards, reward_name)
            if "sensor_cfg" in reward_term.params:
                reward_term.params["sensor_cfg"].body_names = [".*_foot"]
            if "asset_cfg" in reward_term.params:
                reward_term.params["asset_cfg"].body_names = [".*_foot"]
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [r"^(?!.*_foot).*"]


@configclass
class Q25ShootingStabilityFinetuneEnvCfg(Q25ShootingStabilityEnvCfg):
    """Q25 微调：从阶段 15（主动瞄准）起，15–最高阶段晋级/回退。"""

    shooting_train_max_stage: int = SHOOTING_CURRICULUM_NUM_STAGES
    shooting_curriculum_start_stage: int = SHOOTING_FINETUNE_START_STAGE
    shooting_curriculum_min_stage: int = SHOOTING_FINETUNE_MIN_STAGE

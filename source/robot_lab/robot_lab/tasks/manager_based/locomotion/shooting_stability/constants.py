# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""射击稳定性任务共享常量。"""

from __future__ import annotations

import math

from dataclasses import dataclass, field

# 靶场几何
TARGET_DISTANCE_M = 100.0
TARGET_DISTANCE_RANGE_M = (95.0, 105.0)
TARGET_HEIGHT_M = 1.3
TARGET_BOARD_SIZE_M = (0.02, 0.5, 0.5)
TARGET_HIT_RADIUS_M = 0.25
# 瞄准指数核 std（米）：100 m 处横向脱靶量
AIM_LATERAL_MISS_STD_M = 0.12
AIM_LATERAL_MISS_L2_CAP_M = 1.5

# 重置
RESET_YAW_RANGE = (0.0, 0.0)
TARGET_AZIMUTH_RANGE_DEG = (-2.5, 2.5)
TARGET_AZIMUTH_RANGE_RAD = (math.radians(-2.5), math.radians(2.5))
PLANTED_TWIST_HIP_GAIN = 3.2
PLAY_CO_ROTATE_ROOT_YAW = True
RESET_STAND_HEIGHT_Q25 = 0.45
RESET_STAND_HEIGHT_Q20A = 0.5

RECOIL_FORCE_STAGE1 = (0.0, 0.0)
# 后座力强度只表示幅值（N），方向在 mdp.apply_periodic_recoil_force 中固定为枪口 -X。
RECOIL_FORCE_RANGE_N = (32.0, 40.0)
# 后座力冲击触发间隔（固定 80 ms；interval_range 上下界相同即无随机）
RECOIL_INTERVAL_S = (0.08, 0.08)
# 连发保持窗：≥ 2× 射速间隔，使 recoil_* 在机枪式连射下计时器不断档、全程强调抗后座
_RECOIL_INTERVAL_CENTER_S = RECOIL_INTERVAL_S[0]
RECOIL_AIM_RETENTION_S = _RECOIL_INTERVAL_CENTER_S * 2.0

SHOOTING_CURRICULUM_BUDGET_ITERS = 30_000
SHOOTING_CURRICULUM_STEPS_PER_ITER = 24
SHOOTING_CURRICULUM_TOTAL_ENV_STEPS = SHOOTING_CURRICULUM_BUDGET_ITERS * SHOOTING_CURRICULUM_STEPS_PER_ITER

# 课程健康：阶段>1 时，平均 episode 长度低于此值先退一级；严重塌陷才回阶段 1
CURRICULUM_DEMOTE_MEAN_EP_LEN = 900.0
CURRICULUM_HIGH_STAGE_DEMOTE_MEAN_EP_LEN = 1300.0
CURRICULUM_HIGH_STAGE_DEMOTE_START = 7
CURRICULUM_RESET_MEAN_EP_LEN = 200.0
CURRICULUM_DEMOTE_STABLE_CHECKS = 2


@dataclass(frozen=True)
class ShootingCurriculumStageCfg:
    """单阶段课程：后座力强度 + 晋级门槛（晋级逻辑对齐 velocity/command_levels）。"""

    stage: int
    name: str
    recoil_force_range: tuple[float, float]
    recoil_interval_s: tuple[float, float]
    min_steps_in_stage: int
    promotion_reward_term: str
    promotion_reward_ratio: float
    min_mean_episode_length: float = 80.0
    stable_checks_required: int = 3
    robot_yaw_range: tuple[float, float] = (0.0, 0.0)
    target_azimuth_range: tuple[float, float] = (0.0, 0.0)
    co_rotate_root_yaw_at_reset: bool = False
    aim_lateral_miss_std_m: float = AIM_LATERAL_MISS_STD_M
    recoil_aim_std_m: float = 0.08
    reward_weights: dict[str, float] = field(default_factory=dict)


# --- Q25 力矩上限与奖励正则（基准：velocity/deeprobotics_q25/rough_env_cfg.py @ 84/160 N·m）---
Q25_HIP_THIGH_EFFORT_LIMIT_NM = 85.0
Q25_CALF_EFFORT_LIMIT_NM = 180.0
Q25_REF_HIP_THIGH_EFFORT_NM = 84.0
Q25_REF_CALF_EFFORT_NM = 160.0

# velocity Q25 rough 任务中的正则权重
Q25_VELOCITY_JOINT_TORQUES_L2 = -2.5e-5
Q25_VELOCITY_JOINT_ACC_L2 = -2.5e-7
Q25_VELOCITY_JOINT_POWER = -2.0e-5
Q25_VELOCITY_CONTACT_FORCES = -1.5e-4
Q25_VELOCITY_ACTION_RATE_L2 = -0.01
Q25_VELOCITY_ANG_VEL_XY_L2 = -0.05
Q25_VELOCITY_JOINT_VEL_L2 = 0.0
Q25_VELOCITY_BODY_LIN_ACC_L2 = 0.0

# 85/180 N·m 下早期实测力矩约为健康 run 的 ~1.6×，在 effort 缩放后再加强一档
Q25_HIGH_TORQUE_EXTRA_PENALTY_SCALE = 1.5


def _q25_grouped_effort_l2_sum(hip_thigh_limit_nm: float, calf_limit_nm: float) -> float:
    """8 hip/thigh + 4 calf joints."""
    return 8.0 * hip_thigh_limit_nm**2 + 4.0 * calf_limit_nm**2


_Q25_REF_EFFORT_L2_SUM = _q25_grouped_effort_l2_sum(Q25_REF_HIP_THIGH_EFFORT_NM, Q25_REF_CALF_EFFORT_NM)
_Q25_EFFORT_L2_SUM = _q25_grouped_effort_l2_sum(Q25_HIP_THIGH_EFFORT_LIMIT_NM, Q25_CALF_EFFORT_LIMIT_NM)
Q25_EFFORT_L2_WEIGHT_SCALE = _Q25_EFFORT_L2_SUM / _Q25_REF_EFFORT_L2_SUM
Q25_CALF_EFFORT_WEIGHT_SCALE = Q25_CALF_EFFORT_LIMIT_NM / Q25_REF_CALF_EFFORT_NM

Q25_JOINT_TORQUES_L2_WEIGHT = (
    Q25_VELOCITY_JOINT_TORQUES_L2 * Q25_EFFORT_L2_WEIGHT_SCALE * Q25_HIGH_TORQUE_EXTRA_PENALTY_SCALE
)
Q25_JOINT_POWER_WEIGHT = Q25_VELOCITY_JOINT_POWER * Q25_EFFORT_L2_WEIGHT_SCALE * Q25_HIGH_TORQUE_EXTRA_PENALTY_SCALE
Q25_JOINT_ACC_L2_WEIGHT = (
    Q25_VELOCITY_JOINT_ACC_L2 * Q25_CALF_EFFORT_WEIGHT_SCALE * Q25_HIGH_TORQUE_EXTRA_PENALTY_SCALE
)
Q25_CONTACT_FORCES_WEIGHT = (
    Q25_VELOCITY_CONTACT_FORCES * Q25_CALF_EFFORT_WEIGHT_SCALE * Q25_HIGH_TORQUE_EXTRA_PENALTY_SCALE
)
Q25_ACTION_RATE_L2_WEIGHT = Q25_VELOCITY_ACTION_RATE_L2 * Q25_HIGH_TORQUE_EXTRA_PENALTY_SCALE
Q25_ANG_VEL_XY_L2_WEIGHT = Q25_VELOCITY_ANG_VEL_XY_L2
Q25_JOINT_VEL_L2_WEIGHT = Q25_VELOCITY_JOINT_VEL_L2
Q25_BODY_LIN_ACC_L2_WEIGHT = Q25_VELOCITY_BODY_LIN_ACC_L2
# 静止射击比 locomotion 更需要抑制关节抖动；课程各阶段会再覆盖此值
Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT = -1.5e-6

# 8 阶段课程（靶方位 ±2.5°，详见 README.md）
# 1 站稳：无后座、靶 0°，只学四足贴地与少摔倒
# 2 瞄准：无后座、±2.5°、reset 共转 yaw，学保持枪口指向（不要求主动转机身）
# 3–6 递增强后座：±2.5°、共转，在微→强后座下仍能瞄准并站住
# 7 主动瞄准过渡：±2.5°、不共转、无后座，先学 yaw/扭身对准偏靶
# 8 主动瞄准微后座精训：同 7，加到微后座；满后座需另开后续课程
# 晋级：1→feet_planted_static；2–7→aim_alignment_exp；8 不晋级
# 健康：普通阶段 mean_ep_len<900 连续 2 次退级；阶段 7+ 低于 1300 立即退一级
SHOOTING_CURRICULUM_STAGES: tuple[ShootingCurriculumStageCfg, ...] = (
    ShootingCurriculumStageCfg(
        stage=1,
        name="stand_no_recoil",
        recoil_force_range=(0.0, 0.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=20_000,
        promotion_reward_term="feet_planted_static",
        promotion_reward_ratio=0.45,
        min_mean_episode_length=800.0,
        target_azimuth_range=(0.0, 0.0),
        reward_weights={
            "on_target_hit": 0.0,
            "aim_alignment_exp": 0.0,
            "muzzle_aim_accuracy": 0.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 0.0,
            "recoil_aim_retention": 0.0,
            "recoil_posture_stability": 0.0,
            "muzzle_stability_at_shooting": 0.0,
            "feet_planted_static": 40.0,
            "feet_slide_static": -5.0,
            "base_xy_drift_l2": -4.0,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "flat_orientation_l2": -0.2,
            "action_rate_l2": -0.10,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    ),
    ShootingCurriculumStageCfg(
        stage=2,
        name="aim_no_recoil",
        recoil_force_range=(0.0, 0.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=18_000,
        promotion_reward_term="aim_alignment_exp",
        # 晋级看 aim 内核均值 exp(-miss/std) > 此比例（成功 run 阶段 2 约 0.41）
        promotion_reward_ratio=0.35,
        min_mean_episode_length=1200.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=True,
        aim_lateral_miss_std_m=0.30,
        recoil_aim_std_m=0.12,
        reward_weights={
            "on_target_hit": 8.0,
            "aim_alignment_exp": 22.0,
            "muzzle_aim_accuracy": 5.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 2.0,
            "root_yaw_hold_l2": -1.0,
            "recoil_aim_retention": 0.0,
            "recoil_posture_stability": 0.0,
            "muzzle_stability_at_shooting": 0.0,
            "feet_planted_static": 36.0,
            "feet_slide_static": -4.0,
            "base_xy_drift_l2": -5.0,
            "ang_vel_xy_l2": -0.8,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "flat_orientation_l2": -0.2,
            "action_rate_l2": -0.125,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    ),
    ShootingCurriculumStageCfg(
        stage=3,
        name="light_recoil",
        recoil_force_range=(2.0, 4.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=30_000,
        promotion_reward_term="aim_alignment_exp",
        promotion_reward_ratio=0.42,
        min_mean_episode_length=1200.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=True,
        aim_lateral_miss_std_m=0.24,
        recoil_aim_std_m=0.16,
        reward_weights={
            "on_target_hit": 8.0,
            "aim_alignment_exp": 22.0,
            "muzzle_aim_accuracy": 5.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 4.0,
            "root_yaw_hold_l2": -1.0,
            "recoil_aim_retention": 8.0,
            "recoil_posture_stability": 12.0,
            "muzzle_stability_at_shooting": 4.0,
            "feet_planted_static": 36.0,
            "feet_slide_static": -4.0,
            "base_xy_drift_l2": -5.0,
            "ang_vel_xy_l2": -1.0,
            "flat_orientation_l2": -0.2,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "action_rate_l2": -0.15,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    ),
    ShootingCurriculumStageCfg(
        stage=4,
        name="medium_recoil",
        recoil_force_range=(4.0, 8.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=34_000,
        promotion_reward_term="aim_alignment_exp",
        promotion_reward_ratio=0.44,
        min_mean_episode_length=1250.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=True,
        aim_lateral_miss_std_m=0.20,
        recoil_aim_std_m=0.14,
        reward_weights={
            "on_target_hit": 6.0,
            "aim_alignment_exp": 20.0,
            "muzzle_aim_accuracy": 5.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 6.0,
            "root_yaw_hold_l2": -1.0,
            "recoil_aim_retention": 12.0,
            "recoil_posture_stability": 14.0,
            "muzzle_stability_at_shooting": 6.0,
            "feet_planted_static": 34.0,
            "feet_slide_static": -5.0,
            "base_xy_drift_l2": -6.0,
            "ang_vel_xy_l2": -1.0,
            "flat_orientation_l2": -0.2,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "action_rate_l2": -0.175,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    ),
    ShootingCurriculumStageCfg(
        stage=5,
        name="strong_recoil",
        recoil_force_range=(8.0, 14.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=38_000,
        promotion_reward_term="aim_alignment_exp",
        promotion_reward_ratio=0.42,
        min_mean_episode_length=1300.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=True,
        aim_lateral_miss_std_m=0.17,
        recoil_aim_std_m=0.12,
        reward_weights={
            "on_target_hit": 6.0,
            "aim_alignment_exp": 16.0,
            "muzzle_aim_accuracy": 5.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 8.0,
            "root_yaw_hold_l2": -1.0,
            "recoil_aim_retention": 18.0,
            "recoil_posture_stability": 16.0,
            "muzzle_stability_at_shooting": 10.0,
            "feet_planted_static": 32.0,
            "feet_slide_static": -5.0,
            "base_xy_drift_l2": -7.0,
            "ang_vel_xy_l2": -1.0,
            "flat_orientation_l2": -0.2,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "action_rate_l2": -0.19,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    ),
    ShootingCurriculumStageCfg(
        stage=6,
        name="heavy_recoil",
        recoil_force_range=(14.0, 22.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=42_000,
        promotion_reward_term="aim_alignment_exp",
        promotion_reward_ratio=0.40,
        min_mean_episode_length=1350.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=True,
        aim_lateral_miss_std_m=0.14,
        recoil_aim_std_m=0.10,
        reward_weights={
            "on_target_hit": 6.0,
            "aim_alignment_exp": 15.0,
            "muzzle_aim_accuracy": 5.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 10.0,
            "root_yaw_hold_l2": -1.0,
            "recoil_aim_retention": 24.0,
            "recoil_posture_stability": 18.0,
            "muzzle_stability_at_shooting": 11.0,
            "feet_planted_static": 30.0,
            "feet_slide_static": -6.0,
            "base_xy_drift_l2": -7.0,
            "ang_vel_xy_l2": -1.0,
            "flat_orientation_l2": -0.2,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "action_rate_l2": -0.15,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    ),
    ShootingCurriculumStageCfg(
        stage=7,
        name="active_aim_no_recoil",
        recoil_force_range=(0.0, 0.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=60_000,
        promotion_reward_term="aim_alignment_exp",
        promotion_reward_ratio=0.35,
        min_mean_episode_length=1450.0,
        stable_checks_required=8,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=False,
        aim_lateral_miss_std_m=0.18,
        recoil_aim_std_m=0.14,
        reward_weights={
            "on_target_hit": 8.0,
            "aim_alignment_exp": 18.0,
            "muzzle_aim_accuracy": 5.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 18.0,
            "recoil_aim_retention": 0.0,
            "recoil_posture_stability": 0.0,
            "muzzle_stability_at_shooting": 0.0,
            "feet_planted_static": 38.0,
            "feet_slide_static": -6.0,
            "base_xy_drift_l2": -10.0,
            "ang_vel_xy_l2": -1.2,
            "flat_orientation_l2": -0.2,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "action_rate_l2": -0.15,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    ),
    ShootingCurriculumStageCfg(
        stage=8,
        name="active_aim_micro_recoil_refine",
        recoil_force_range=(2.0, 4.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=0,
        promotion_reward_term="recoil_aim_retention",
        promotion_reward_ratio=0.0,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=False,
        aim_lateral_miss_std_m=0.16,
        recoil_aim_std_m=0.12,
        reward_weights={
            "on_target_hit": 10.0,
            "aim_alignment_exp": 18.0,
            "muzzle_aim_accuracy": 6.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 22.0,
            "recoil_aim_retention": 10.0,
            "recoil_posture_stability": 18.0,
            "muzzle_stability_at_shooting": 6.0,
            "feet_planted_static": 38.0,
            "feet_slide_static": -6.0,
            "base_xy_drift_l2": -10.0,
            "ang_vel_xy_l2": -1.2,
            "flat_orientation_l2": -0.2,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "action_rate_l2": -0.16,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    ),
)

SHOOTING_CURRICULUM_NUM_STAGES = len(SHOOTING_CURRICULUM_STAGES)
PLAY_DEFAULT_CURRICULUM_STAGE = 2

# 课程各阶段共享的基线正则（对齐 velocity/Q25 + 85/180 N·m 加强）
SHOOTING_BASE_STABILITY_REWARDS: dict[str, float] = {
    "upward": 1.5,
    "base_height_l2": -4.0,
    "flat_orientation_l2": -0.3,
    "body_lin_acc_l2": Q25_BODY_LIN_ACC_L2_WEIGHT,
    "joint_torques_l2": Q25_JOINT_TORQUES_L2_WEIGHT,
    "joint_acc_l2": Q25_JOINT_ACC_L2_WEIGHT,
    "joint_power": Q25_JOINT_POWER_WEIGHT,
    "joint_vel_l2": Q25_JOINT_VEL_L2_WEIGHT,
    "action_rate_l2": Q25_ACTION_RATE_L2_WEIGHT,
    "joint_pos_limits": -5.0,
    "undesired_contacts": -1.0,
    "contact_forces": Q25_CONTACT_FORCES_WEIGHT,
    "feet_slide": -0.5,
    "feet_stumble": -0.2,
    "feet_height_body": -1.0,
    "feet_air_time_variance": -0.5,
    "joint_mirror": -0.05,
    "action_sync": -0.05,
    "track_lin_vel_xy_exp": 1.5,
    "track_ang_vel_z_exp": 0.8,
    "feet_contact_without_cmd": 0.5,
    "lin_vel_z_l2": -2.0,
    "ang_vel_xy_l2": Q25_ANG_VEL_XY_L2_WEIGHT,
}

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
# 靶板 Cuboid 尺寸 (厚度 X, 宽 Y, 高 Z)，单位 m：20 mm × 500 mm × 1000 mm
TARGET_BOARD_SIZE_M = (0.02, 0.5, 1.0)
# 横向命中半径：宽 500 mm 的一半（命中判定仍只看横向脱靶量）
TARGET_HIT_RADIUS_M = 0.25
# 瞄准指数核 std（米）：100 m 处横向脱靶量
AIM_LATERAL_MISS_STD_M = 0.12
AIM_LATERAL_MISS_L2_CAP_M = 1.5

# 重置
RESET_YAW_RANGE = (0.0, 0.0)
TARGET_AZIMUTH_RANGE_DEG = (-2.5, 2.5)
TARGET_AZIMUTH_RANGE_RAD = (math.radians(-2.5), math.radians(2.5))
# 主动瞄准入门：先 ±1°（阶段 15），阶段 16+ 保持 ±2.5° 并逐级增加固定后座
TARGET_AZIMUTH_RANGE_EASY_DEG = (-1.0, 1.0)
TARGET_AZIMUTH_RANGE_EASY_RAD = (math.radians(-1.0), math.radians(1.0))
PLANTED_TWIST_HIP_GAIN = 3.2
# Play 默认与最高课程阶段一致：阶段 26 不共转 reset yaw
PLAY_CO_ROTATE_ROOT_YAW = False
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

SHOOTING_CURRICULUM_BUDGET_ITERS = 80_000
SHOOTING_CURRICULUM_STEPS_PER_ITER = 24
SHOOTING_CURRICULUM_TOTAL_ENV_STEPS = SHOOTING_CURRICULUM_BUDGET_ITERS * SHOOTING_CURRICULUM_STEPS_PER_ITER

# 课程健康：阶段>1 时，平均 episode 长度低于此值先退一级
CURRICULUM_DEMOTE_MEAN_EP_LEN = 900.0
CURRICULUM_HIGH_STAGE_DEMOTE_MEAN_EP_LEN = 1250.0
CURRICULUM_HIGH_STAGE_DEMOTE_START = 15
# 阶段 9–13（14 N+ 共转后座）：更早用 1250 步 demote，避免脚滑到 ep_len≈900 才退
CURRICULUM_RECOIL_DEMOTE_START = 9
CURRICULUM_RESET_MEAN_EP_LEN = 200.0
CURRICULUM_DEMOTE_STABLE_CHECKS = 3
# 阶段 2–3（站稳/瞄准）回退需更多连续确认，避免 reset 批次 ep_len 抖动误触发
CURRICULUM_EARLY_STAGE_DEMOTE_STABLE_CHECKS = 5
CURRICULUM_EARLY_STAGE_DEMOTE_MAX = 3
# 每个 RL iteration 内最多 demote 一次，避免同 iter 多批 reset 连退多级
CURRICULUM_MAX_DEMOTES_PER_ITER = 1
# 阶段 2+ 回退时最低不低于 2，避免 Stage 2 打回 Stage 1 导致奖励分布突变与 value 雪崩
CURRICULUM_DEMOTE_FLOOR_STAGE_MAIN = 2
# 阶段 8–13 高后座回退时最低不低于 8（12 N）；含 stage 8 自身，避免 8→7→1 连锁
CURRICULUM_DEMOTE_FLOOR_STAGE_RECOIL_HIGH = 8
# 阶段 14 回退时最低不低于 13，避免扭身阶段失败直接洗掉共转后座
CURRICULUM_DEMOTE_FLOOR_STAGE14 = 13
# 阶段 15+ 回退时最低不低于 14，避免洗掉足端锚定扭身
CURRICULUM_DEMOTE_FLOOR_STAGE_TWIST = 14
# 主训练走完全部 26 阶段（14 扭身 → 15–26 扭身瞄准+后座）；下方在课程表定义后同步为 NUM_STAGES
SHOOTING_MAIN_TRAIN_MAX_STAGE = 26
SHOOTING_FINETUNE_START_STAGE = 15
SHOOTING_FINETUNE_MIN_STAGE = 15
SHOOTING_FINETUNE_MAX_ITERATIONS = 80_000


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
    # 可选第二晋级门槛（如高后座阶段同时要求 feet_planted）
    promotion_aux_reward_term: str = ""
    promotion_aux_reward_ratio: float = 0.0
    min_mean_episode_length: float = 80.0
    stable_checks_required: int = 3
    robot_yaw_range: tuple[float, float] = (0.0, 0.0)
    target_azimuth_range: tuple[float, float] = (0.0, 0.0)
    co_rotate_root_yaw_at_reset: bool = False
    aim_lateral_miss_std_m: float = AIM_LATERAL_MISS_STD_M
    recoil_aim_std_m: float = 0.08
    twist_yaw_std_rad: float = 0.10
    twist_motion_yaw_rate_std_rad: float = 0.12
    twist_motion_yaw_rate_cap_rad_s: float = 0.8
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

def _fixed_recoil(force_n: float) -> tuple[float, float]:
    """课程后座力幅值（N）；上下界相同即该阶段固定值，不再随机采样。"""
    return (force_n, force_n)


# 共转瞄准 + 递增强后座：每阶段一个固定幅值（N）
RECOIL_CO_ROTATE_FORCES_N: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0)


def _make_co_rotate_recoil_stage(stage: int, force_n: float) -> ShootingCurriculumStageCfg:
    """按固定后座力幅值生成共转瞄准课程阶段（阶段 3 起）。"""
    t = (force_n - RECOIL_CO_ROTATE_FORCES_N[0]) / (
        RECOIL_CO_ROTATE_FORCES_N[-1] - RECOIL_CO_ROTATE_FORCES_N[0]
    )
    t = max(0.0, min(1.0, t))
    high_recoil = force_n >= 14.0
    very_high_recoil = force_n >= 16.0
    if force_n <= 12.0:
        min_steps = 18_000
    elif very_high_recoil:
        min_steps = 26_000
    else:
        min_steps = 22_000
    feet_weight = 35.0 if high_recoil else 36.0 - 6.0 * t
    aux_term = "feet_planted_static" if high_recoil else ""
    aux_ratio = 0.40 if high_recoil else 0.0
    return ShootingCurriculumStageCfg(
        stage=stage,
        name=f"recoil_{int(force_n)}n_co_rotate",
        recoil_force_range=_fixed_recoil(force_n),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=min_steps,
        promotion_reward_term="aim_alignment_exp",
        promotion_reward_ratio=0.36 - 0.02 * t,
        promotion_aux_reward_term=aux_term,
        promotion_aux_reward_ratio=aux_ratio,
        min_mean_episode_length=1200.0 + 150.0 * t,
        stable_checks_required=5 if very_high_recoil else 3,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=True,
        aim_lateral_miss_std_m=0.24 - 0.10 * t,
        recoil_aim_std_m=0.16 - 0.06 * t,
        reward_weights={
            "on_target_hit": 8.0 if force_n <= 8.0 else 6.0,
            "aim_alignment_exp": 22.0 if force_n <= 8.0 else (20.0 if force_n <= 14.0 else 15.0),
            "muzzle_aim_accuracy": 5.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 4.0 + 6.0 * t,
            "root_yaw_hold_l2": -1.0,
            "recoil_aim_retention": 8.0 + 16.0 * t,
            "recoil_posture_stability": 12.0 + 6.0 * t,
            "muzzle_stability_at_shooting": 4.0 + 7.0 * t,
            "feet_planted_static": feet_weight,
            "feet_slide_static": -4.0 - t,
            "base_xy_drift_l2": -5.0 - 2.0 * t,
            "ang_vel_xy_l2": -1.0,
            "flat_orientation_l2": -0.2,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "action_rate_l2": -0.15 - 0.04 * t,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    )


# 主动瞄准 + 递增强后座（±2.5°、不共转）：阶段 18 起在 4 N 之上继续递增
RECOIL_ACTIVE_AIM_FORCES_N: tuple[float, ...] = (6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0)


def _make_active_aim_recoil_stage(stage: int, force_n: float, *, terminal: bool = False) -> ShootingCurriculumStageCfg:
    """主动瞄准（不共转、±2.5°）+ 固定后座力幅值；terminal 为微调封顶阶段。"""
    t = (force_n - 2.0) / (22.0 - 2.0)
    t = max(0.0, min(1.0, t))
    return ShootingCurriculumStageCfg(
        stage=stage,
        name=f"active_aim_recoil_{int(force_n)}n",
        recoil_force_range=_fixed_recoil(force_n),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=0 if terminal else (24_000 if force_n <= 12.0 else 28_000),
        promotion_reward_term="recoil_aim_retention" if terminal else "aim_alignment_exp",
        promotion_reward_ratio=0.0 if terminal else (0.30 - 0.02 * t),
        min_mean_episode_length=1400.0 + 100.0 * t,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=False,
        aim_lateral_miss_std_m=0.18 - 0.04 * t,
        recoil_aim_std_m=0.13 - 0.03 * t,
        reward_weights={
            "on_target_hit": 10.0 - 2.0 * t,
            "aim_alignment_exp": 18.0 - 3.0 * t,
            "muzzle_aim_accuracy": 6.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 20.0 + 4.0 * t,
            "body_twist_planted": max(8.0, 14.0 - 4.0 * t),
            "recoil_aim_retention": 8.0 + 20.0 * t,
            "recoil_posture_stability": 16.0 + 6.0 * t,
            "muzzle_stability_at_shooting": 5.0 + 7.0 * t,
            "feet_planted_static": 38.0 - 4.0 * t,
            "feet_slide_static": -6.0 - 0.5 * t,
            "base_xy_drift_l2": -10.0 - 2.0 * t,
            "ang_vel_xy_l2": -1.2,
            "flat_orientation_l2": -0.2,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "action_rate_l2": -0.16 - 0.02 * t,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    )


# 26 阶段课程（详见 README.md）
# 1 站稳 + 轻量瞄准预热：无后座、靶 0°
# 2 共转瞄准：无后座；晋级 aim + on_target_hit 双门槛
# 3–13 共转瞄准 + 固定幅值递增强后座（2–22 N）
# 14 足端锚定扭身：±1°、不共转、无后座
# 15 扭身瞄准入门：±1°、不共转、无后座
# 16–26 扭身瞄准 + 固定后座：±2.5°、不共转（16=2 N … 26=22 N）
# 晋级：1→feet；2→aim+hit；14→twist_motion；15→twist_aim；3–13/16–25→aim（9+ 另需 feet）；26 不晋级

# 各阶段 reward_weights 可覆盖的项；未列出的阶段权重会在切换时清零，避免回退后残留
SHOOTING_STAGE_OVERLAY_REWARD_TERMS: tuple[str, ...] = (
    "on_target_hit",
    "aim_alignment_exp",
    "muzzle_aim_accuracy",
    "aim_lateral_miss_l2",
    "body_twist_planted",
    "body_twist_motion_planted",
    "body_twist_aim_planted",
    "root_yaw_hold_l2",
    "recoil_aim_retention",
    "recoil_posture_stability",
    "muzzle_stability_at_shooting",
    "feet_planted_static",
    "feet_slide_static",
    "base_xy_drift_l2",
    "ang_vel_xy_l2",
    "flat_orientation_l2",
    "stand_still",
    "joint_pos_penalty",
    "action_rate_l2",
    "joint_acc_l2",
    "upward",
)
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
            "on_target_hit": 4.0,
            # 阶段 1 轻量瞄准预热（靶正前方 0°），避免 Stage 2 从纯站稳硬切到瞄准
            "aim_alignment_exp": 14.0,
            "muzzle_aim_accuracy": 4.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 0.0,
            "root_yaw_hold_l2": -0.8,
            "recoil_aim_retention": 0.0,
            "recoil_posture_stability": 0.0,
            "muzzle_stability_at_shooting": 0.0,
            "feet_planted_static": 38.0,
            "feet_slide_static": -5.0,
            "base_xy_drift_l2": -4.0,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "flat_orientation_l2": -0.2,
            "ang_vel_xy_l2": Q25_ANG_VEL_XY_L2_WEIGHT,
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
        promotion_reward_ratio=0.28,
        promotion_aux_reward_term="on_target_hit",
        promotion_aux_reward_ratio=0.04,
        min_mean_episode_length=1200.0,
        stable_checks_required=3,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=True,
        aim_lateral_miss_std_m=0.30,
        recoil_aim_std_m=0.12,
        reward_weights={
            "on_target_hit": 12.0,
            "aim_alignment_exp": 34.0,
            "muzzle_aim_accuracy": 8.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 2.0,
            "root_yaw_hold_l2": -2.5,
            "recoil_aim_retention": 0.0,
            "recoil_posture_stability": 0.0,
            "muzzle_stability_at_shooting": 0.0,
            "feet_planted_static": 32.0,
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
    *tuple(
        _make_co_rotate_recoil_stage(stage=3 + i, force_n=force_n)
        for i, force_n in enumerate(RECOIL_CO_ROTATE_FORCES_N)
    ),
    ShootingCurriculumStageCfg(
        stage=14,
        name="planted_body_twist",
        recoil_force_range=_fixed_recoil(0.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=35_000,
        promotion_reward_term="body_twist_motion_planted",
        promotion_reward_ratio=0.22,
        min_mean_episode_length=1300.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_EASY_RAD,
        co_rotate_root_yaw_at_reset=False,
        aim_lateral_miss_std_m=0.32,
        recoil_aim_std_m=0.16,
        twist_motion_yaw_rate_std_rad=0.10,
        twist_motion_yaw_rate_cap_rad_s=0.75,
        reward_weights={
            "on_target_hit": 0.0,
            "aim_alignment_exp": 0.0,
            "muzzle_aim_accuracy": 0.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_planted": 0.0,
            "body_twist_motion_planted": 44.0,
            "body_twist_aim_planted": 0.0,
            "recoil_aim_retention": 0.0,
            "recoil_posture_stability": 0.0,
            "muzzle_stability_at_shooting": 0.0,
            "feet_planted_static": 38.0,
            "feet_slide_static": -12.0,
            "base_xy_drift_l2": -20.0,
            "ang_vel_xy_l2": -1.4,
            "flat_orientation_l2": -0.35,
            "stand_still": -2.5,
            "joint_pos_penalty": -0.6,
            "action_rate_l2": -0.10,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    ),
    ShootingCurriculumStageCfg(
        stage=15,
        name="active_aim_easy",
        recoil_force_range=_fixed_recoil(0.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=30_000,
        promotion_reward_term="body_twist_aim_planted",
        promotion_reward_ratio=0.22,
        min_mean_episode_length=1400.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_EASY_RAD,
        co_rotate_root_yaw_at_reset=False,
        aim_lateral_miss_std_m=0.20,
        recoil_aim_std_m=0.14,
        twist_yaw_std_rad=0.10,
        reward_weights={
            "on_target_hit": 6.0,
            "aim_alignment_exp": 16.0,
            "muzzle_aim_accuracy": 5.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_planted": 14.0,
            "body_twist_aim_planted": 24.0,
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
        stage=16,
        name="active_aim_micro_recoil_2n",
        recoil_force_range=_fixed_recoil(2.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=24_000,
        promotion_reward_term="aim_alignment_exp",
        promotion_reward_ratio=0.30,
        min_mean_episode_length=1400.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=False,
        aim_lateral_miss_std_m=0.18,
        recoil_aim_std_m=0.13,
        reward_weights={
            "on_target_hit": 9.0,
            "aim_alignment_exp": 18.0,
            "muzzle_aim_accuracy": 6.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_planted": 12.0,
            "body_twist_aim_planted": 20.0,
            "recoil_aim_retention": 8.0,
            "recoil_posture_stability": 16.0,
            "muzzle_stability_at_shooting": 5.0,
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
    ShootingCurriculumStageCfg(
        stage=17,
        name="active_aim_micro_recoil_4n",
        recoil_force_range=_fixed_recoil(4.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=24_000,
        promotion_reward_term="aim_alignment_exp",
        promotion_reward_ratio=0.29,
        min_mean_episode_length=1400.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=False,
        aim_lateral_miss_std_m=0.17,
        recoil_aim_std_m=0.125,
        reward_weights={
            "on_target_hit": 9.5,
            "aim_alignment_exp": 17.5,
            "muzzle_aim_accuracy": 6.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_planted": 10.0,
            "body_twist_aim_planted": 21.0,
            "recoil_aim_retention": 9.0,
            "recoil_posture_stability": 17.0,
            "muzzle_stability_at_shooting": 5.5,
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
    *tuple(
        _make_active_aim_recoil_stage(
            stage=18 + i,
            force_n=force_n,
            terminal=(i == len(RECOIL_ACTIVE_AIM_FORCES_N) - 1),
        )
        for i, force_n in enumerate(RECOIL_ACTIVE_AIM_FORCES_N)
    ),
)

SHOOTING_CURRICULUM_NUM_STAGES = len(SHOOTING_CURRICULUM_STAGES)
SHOOTING_MAIN_TRAIN_MAX_STAGE = SHOOTING_CURRICULUM_NUM_STAGES
# Play 默认使用最高难度课程（阶段 26：扭身瞄准 + 22 N 后座）
PLAY_DEFAULT_CURRICULUM_STAGE = SHOOTING_CURRICULUM_NUM_STAGES
# 阶段 14+ 与训练一致：每 reset 随机靶距/方位，不固定 demo 靶位
PLAY_TRAINING_MATCH_STAGE_MIN = 14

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

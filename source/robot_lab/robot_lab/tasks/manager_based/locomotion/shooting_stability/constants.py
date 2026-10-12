# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""射击稳定性任务共享常量。"""

from __future__ import annotations

import math

from dataclasses import dataclass, field, replace

# 靶场几何
TARGET_DISTANCE_M = 100.0
TARGET_DISTANCE_RANGE_M = (95.0, 105.0)
# 国标半身靶：靶心距地 1.4 m
TARGET_HEIGHT_M = 1.4
# 国标半身靶 Cuboid (厚度 X, 宽 Y, 高 Z)：10 mm × 500 mm × 1000 mm
TARGET_BOARD_SIZE_M = (0.01, 0.5, 1.0)
# 横向命中半径：宽 500 mm 的一半（命中判定仍只看横向脱靶量）
TARGET_HIT_RADIUS_M = 0.25
# 瞄准指数核 std（米）：100 m 处横向脱靶量
AIM_LATERAL_MISS_STD_M = 0.12
AIM_LATERAL_MISS_L2_CAP_M = 1.5

# 重置
RESET_YAW_RANGE = (0.0, 0.0)
TARGET_AZIMUTH_RANGE_DEG = (-2.5, 2.5)
TARGET_AZIMUTH_RANGE_RAD = (math.radians(-2.5), math.radians(2.5))
# 主动瞄准入门：先 ±1°（阶段 16），阶段 17+ 保持 ±2.5° 并逐级增加固定后座
TARGET_AZIMUTH_RANGE_EASY_DEG = (-1.0, 1.0)
TARGET_AZIMUTH_RANGE_EASY_RAD = (math.radians(-1.0), math.radians(1.0))
# 扭身→主动瞄准过渡：阶段 14/15 先用极小 ±0.3° 方位角，让足端锚定扭身瞄准平滑起步
TARGET_AZIMUTH_RANGE_MICRO_DEG = (-0.3, 0.3)
TARGET_AZIMUTH_RANGE_MICRO_RAD = (math.radians(-0.3), math.radians(0.3))
PLANTED_TWIST_HIP_GAIN = 3.2
# Play 默认与最高课程阶段一致：最高阶段不共转 reset yaw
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
# 阶段 15+ 回退需更多连续「坏批次」确认（配合短 episode 比例，避免少数摔倒主导 reset_ids）
CURRICULUM_HIGH_STAGE_DEMOTE_STABLE_CHECKS = 8
# demote 健康度量：勿直接信任 reset_ids 均值（短 episode 更常出现在 reset 批，造成假阳性）
# 仅当本批「短 episode 比例」超阈值，且 ep_len EMA 也低于门槛时，才累计 demote checks
CURRICULUM_DEMOTE_SHORT_EP_FRACTION = 0.30
CURRICULUM_DEMOTE_EP_LEN_EMA_BETA = 0.95
# demote 后冷却（env steps），避免连续 iter 连锁 18→17→16→15
CURRICULUM_DEMOTE_COOLDOWN_ENV_STEPS = 40_000
# 严重塌缩：绕过峰值 floor / 冷却，允许退回 15 学站稳（否则 floor=16 会把摔倒策略锁死）
CURRICULUM_COLLAPSE_EP_LEN_EMA = 200.0
CURRICULUM_COLLAPSE_SHORT_EP_FRACTION = 0.80
CURRICULUM_COLLAPSE_ESCAPE_STABLE_CHECKS = 3
# 高阶段（16+）晋级确认次数；过短易假晋级→demote 来回（2026-08-12 run 已验证）
SHOOTING_HIGH_STAGE_PROMOTE_STABLE_CHECKS = 12
# 扭身瞄准阶段 stand_still：阶段 14–15 保持 0（扭胯学 yaw 对准时关节偏离默认很大）；
# 从阶段 16（开始吃硬 aim / 后座）起再轻微抑制抖动
SHOOTING_TWIST_STAND_STILL_WEIGHT = -0.5
SHOOTING_TWIST_STAND_STILL_START_STAGE = 16
# 阶段 14–15 用宽松 100 m aim_std（米），仅作弱辅助；主信号是 body_twist_planted（本地 yaw）
SHOOTING_EARLY_TWIST_AIM_STD_M = 2.0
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
# 阶段 15+ 回退最低不低于 15（不允许 15→14 横跳）
CURRICULUM_DEMOTE_FLOOR_STAGE_TWIST = 14  # 保留常量，历史兼容；实际 15+ 用 ACTIVE_AIM
CURRICULUM_DEMOTE_FLOOR_STAGE_ACTIVE_AIM = 15
# 历史最高阶段 ≥18 时，回退最低不低于 16（避免 18→15 洗掉后座瞄准）；严重塌缩时可逃到 15
CURRICULUM_DEMOTE_PEAK_STAGE_RECOIL_TWIST = 18
CURRICULUM_DEMOTE_FLOOR_STAGE_RECOIL_TWIST = 16
# 主训练走完全部阶段（14 扭身 → 15+ 扭身瞄准+后座至 40 N）；下方在课程表定义后同步为 NUM_STAGES
SHOOTING_MAIN_TRAIN_MAX_STAGE = 30
SHOOTING_FINETUNE_START_STAGE = 15
SHOOTING_FINETUNE_MIN_STAGE = 15
SHOOTING_FINETUNE_MAX_ITERATIONS = 80_000

# 两个平级子项目的课程分界（与 velocity 平级，见 shooting_hold / shooting_twist 包）：
#   项目1「靶正对」shooting_hold ：阶段 1–13（共转/正对，无需扭身，后座力 0→22 N）
#   项目2「靶不正对」shooting_twist：阶段 14–30（必须扭身瞄准，后座力 0→40 N）
# 瞄准 / 射击是同一条靶正对课程上的时间切分（部署时先瞄准策略，对准后再换射击策略）：
#   shooting_aim  ：独立的无后座瞄准课程（见 SHOOTING_AIM_CURRICULUM_STAGES），不改 1–30 编号
#   shooting_shoot：阶段 3–13（复位已共转对准，只学后座 2→22 N 下保持指向）
SHOOTING_HOLD_MAX_STAGE = 13
SHOOTING_TWIST_START_STAGE = 14
SHOOTING_SHOOT_START_STAGE = 1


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
    # body_twist_motion_planted 的"机身静止"门控宽度（m/s）：越大越容忍扭身时机身微动，避免奖励自锁
    twist_motion_base_vel_std_ms: float = 0.08
    reward_weights: dict[str, float] = field(default_factory=dict)
    # 射击项目：从瞄准姿态库抽样时用的难度档。空字符串表示不抽样。
    pose_bin: str = ""
    # 水平小扰动（N）。上界为 0 表示关闭。用来筛掉经不起轻推的瞄准姿态。
    stability_probe_force_range: tuple[float, float] = (0.0, 0.0)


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


def _shoot_pose_recoil_stage(stage: int, force_n: float, pose_bin: str) -> ShootingCurriculumStageCfg:
    """射击课程的一档：后座幅值沿用共转阶梯，初始姿态难度由 pose_bin 决定。

    弹道射线打在靶板上的奖励高于贴地。水平小扰动只加在瞄准课程里，射击只保留后座。
    """
    base = _make_co_rotate_recoil_stage(stage, force_n)
    weights = dict(base.reward_weights)
    weights["ballistic_board_hit"] = 48.0
    weights["ballistic_aim_exp"] = 36.0
    weights["aim_alignment_exp"] = max(float(weights.get("aim_alignment_exp", 0.0)), 28.0)
    return replace(
        base,
        name=f"{pose_bin}_recoil_{int(force_n)}n",
        pose_bin=pose_bin,
        reward_weights=weights,
        promotion_reward_term="ballistic_board_hit",
        promotion_reward_ratio=0.20,
        aim_lateral_miss_std_m=max(base.aim_lateral_miss_std_m, 0.60),
        stability_probe_force_range=(0.0, 0.0),
    )


# 射击项目专用课程。先只抽容易姿态把后座 2→22 N 走完，再引入难姿态并从 2 N 重新加。
# 难度按瞄准结束时的关节不对称程度分档，不按世界系靶方位角。
_SHOOT_EASY_FORCES_N = RECOIL_CO_ROTATE_FORCES_N
_SHOOT_HARD_FORCES_N = (2.0, 6.0, 12.0, 18.0, 22.0)
SHOOTING_SHOOT_CURRICULUM_STAGES: tuple[ShootingCurriculumStageCfg, ...] = (
    *tuple(
        _shoot_pose_recoil_stage(stage=1 + i, force_n=force_n, pose_bin="easy")
        for i, force_n in enumerate(_SHOOT_EASY_FORCES_N)
    ),
    *tuple(
        _shoot_pose_recoil_stage(
            stage=1 + len(_SHOOT_EASY_FORCES_N) + i,
            force_n=force_n,
            pose_bin="hard",
        )
        for i, force_n in enumerate(_SHOOT_HARD_FORCES_N)
    ),
)
SHOOTING_SHOOT_HARD_START_STAGE = 1 + len(_SHOOT_EASY_FORCES_N)
SHOOTING_SHOOT_MAX_STAGE = len(SHOOTING_SHOOT_CURRICULUM_STAGES)


# 主动瞄准 + 递增强后座（±2.5°、不共转）：阶段 18–26 为 5→22 N（编号兼容已训 ckpt）；
# 22 N 之后用更大台阶 26→30→34→40，减少「每级白等 min_steps」的墙钟时间。
# t 归一化仍以 22 N 为 1.0（保持 18–26 权重与旧课一致）；>22 N 用 t>1 加强抗后座项。
RECOIL_ACTIVE_AIM_FORCES_N: tuple[float, ...] = (
    5.0,
    8.0,
    10.0,
    12.0,
    14.0,
    16.0,
    18.0,
    20.0,
    22.0,
    26.0,
    30.0,
    34.0,
    40.0,
)
RECOIL_ACTIVE_AIM_T_REF_N = 22.0
RECOIL_ACTIVE_AIM_MAX_N = RECOIL_ACTIVE_AIM_FORCES_N[-1]


def _make_active_aim_recoil_stage(stage: int, force_n: float, *, terminal: bool = False) -> ShootingCurriculumStageCfg:
    """主动瞄准（不共转、±2.5°）+ 固定后座力幅值；terminal 为封顶阶段。"""
    t = max(0.0, (force_n - 2.0) / (RECOIL_ACTIVE_AIM_T_REF_N - 2.0))
    t_std = min(t, 1.0)  # aim/recoil std 不得因 t>1 变负
    t_reward = min(t, 1.0 + (RECOIL_ACTIVE_AIM_MAX_N - RECOIL_ACTIVE_AIM_T_REF_N) / (RECOIL_ACTIVE_AIM_T_REF_N - 2.0))
    # 停留恢复为 7 月可稳定冲到 stage 26 的档位；>22 N 大台阶略加长
    if terminal:
        min_steps = 0
    elif force_n <= 10.0:
        min_steps = 60_000  # ~2500 iter
    elif force_n <= 16.0:
        min_steps = 72_000
    elif force_n <= 22.0:
        min_steps = 80_000
    else:
        min_steps = 80_000
    return ShootingCurriculumStageCfg(
        stage=stage,
        name=f"active_aim_recoil_{int(force_n)}n",
        recoil_force_range=_fixed_recoil(force_n),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=min_steps,
        promotion_reward_term="recoil_aim_retention" if terminal else "aim_alignment_exp",
        # 旧 0.30 / aim_std≈0.17 使阶段 18 raw aim≈0.11 无法晋级；放宽早期后座段
        promotion_reward_ratio=0.0 if terminal else max(0.10, 0.18 - 0.02 * t_std),
        min_mean_episode_length=min(1490.0, 1400.0 + 100.0 * t_std),
        stable_checks_required=SHOOTING_HIGH_STAGE_PROMOTE_STABLE_CHECKS,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=False,
        # ±2.5° 几何 miss≈4.4 m：早期 ~0.65 m，22 N 收到 ~0.25 m；更高后座保持最严 std
        aim_lateral_miss_std_m=max(0.20, 0.75 - 0.50 * t_std),
        recoil_aim_std_m=max(0.15, 0.45 - 0.25 * t_std),
        reward_weights={
            "on_target_hit": max(6.0, 10.0 - 2.0 * t_reward),
            "aim_alignment_exp": max(12.0, 18.0 - 3.0 * t_reward),
            "muzzle_aim_accuracy": 6.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 20.0 + 4.0 * t_reward,
            "body_twist_planted": max(6.0, 14.0 - 4.0 * t_reward),
            "recoil_aim_retention": 8.0 + 20.0 * t_reward,
            "recoil_posture_stability": 16.0 + 6.0 * t_reward,
            "muzzle_stability_at_shooting": 5.0 + 7.0 * t_reward,
            "feet_planted_static": max(28.0, 38.0 - 4.0 * t_reward),
            "feet_slide_static": -4.0 - 0.5 * t_reward,
            "base_xy_drift_l2": -6.0 - 2.0 * t_reward,
            "ang_vel_xy_l2": -1.2,
            "flat_orientation_l2": -0.2,
            "track_ang_vel_z_exp": 0.0,
            "stand_still": SHOOTING_TWIST_STAND_STILL_WEIGHT,
            "joint_pos_penalty": -0.5,
            "action_rate_l2": -0.16 - 0.02 * t_reward,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    )


# 30 阶段课程（详见 README.md）
# 1 站稳 + 轻量瞄准预热：无后座、靶 0°
# 2 共转瞄准：无后座；晋级 aim + on_target_hit 双门槛
# 3–13 共转瞄准 + 固定幅值递增强后座（2–22 N）
# 14 足端锚定扭身 + yaw 朝靶：±0.3°、不共转、无后座；晋级 motion+yaw 双门槛
# 15 yaw 扭身瞄准入门：±0.3°、不共转、无后座；晋级 body_twist_planted（非硬 100 m aim）
# 16 扭身瞄准 + 2 N；17 + 4 N；18–26：5→22 N；27–30：26→30→34→40 N
# 晋级停留用稳健档（勿再砍半：2026-08-12 加速档在 15↔16 空转 12h）
# 晋级：1→feet；2→aim+hit；14→twist_motion+twist_planted；15→twist_planted；3–13/16–29→aim；30 不晋级

# 各阶段 reward_weights 可覆盖的项；未列出的阶段权重会在切换时清零，避免回退后残留
SHOOTING_STAGE_OVERLAY_REWARD_TERMS: tuple[str, ...] = (
    "on_target_hit",
    "ballistic_board_hit",
    "ballistic_aim_exp",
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
    "track_ang_vel_z_exp",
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
        # 主：足端扭身运动；辅：本地 yaw 朝靶（避免只学乱扭就晋级）
        promotion_reward_term="body_twist_motion_planted",
        promotion_reward_ratio=0.18,
        promotion_aux_reward_term="body_twist_planted",
        promotion_aux_reward_ratio=0.18,
        min_mean_episode_length=1300.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_MICRO_RAD,
        co_rotate_root_yaw_at_reset=False,
        # 硬 100 m aim 仅弱辅助；主方向信号是 body_twist_planted（yaw）
        aim_lateral_miss_std_m=SHOOTING_EARLY_TWIST_AIM_STD_M,
        recoil_aim_std_m=0.16,
        twist_yaw_std_rad=0.20,
        # 扭身入门：略降 yaw_rate_std（低速转身即给分）、放宽 still 门控（容忍扭身时机身微动）
        twist_motion_yaw_rate_std_rad=0.08,
        twist_motion_yaw_rate_cap_rad_s=0.75,
        twist_motion_base_vel_std_ms=0.25,
        reward_weights={
            "on_target_hit": 0.0,
            # 弱 100 m 辅助（std=2 m）；主方向用 yaw 奖励，避免硬 aim≈0 无梯度
            "aim_alignment_exp": 4.0,
            "muzzle_aim_accuracy": 0.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_planted": 20.0,
            "body_twist_motion_planted": 28.0,
            "body_twist_aim_planted": 0.0,
            "recoil_aim_retention": 0.0,
            "recoil_posture_stability": 0.0,
            "muzzle_stability_at_shooting": 0.0,
            "feet_planted_static": 38.0,
            # 放松站姿惩罚：允许扭身时的合理脚底微滑/机身微移，避免"站着不动"成为强吸引子
            "feet_slide_static": -3.0,
            "base_xy_drift_l2": -5.0,
            "ang_vel_xy_l2": -1.4,
            "flat_orientation_l2": -0.35,
            # 解除零速命令对偏航的压制：本阶段不惩罚 yaw 转动、不惩罚零命令下的关节运动
            "track_ang_vel_z_exp": 0.0,
            "stand_still": 0.0,
            "joint_pos_penalty": -0.3,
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
        # 晋级用本地 yaw 对准（上轮硬 body_twist_aim 峰值仅 ~0.005，无法 >22%）
        promotion_reward_term="body_twist_planted",
        promotion_reward_ratio=0.22,
        min_mean_episode_length=1400.0,
        stable_checks_required=5,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_MICRO_RAD,
        co_rotate_root_yaw_at_reset=False,
        aim_lateral_miss_std_m=SHOOTING_EARLY_TWIST_AIM_STD_M,
        recoil_aim_std_m=0.14,
        twist_yaw_std_rad=0.15,
        reward_weights={
            "on_target_hit": 4.0,
            "aim_alignment_exp": 8.0,
            "muzzle_aim_accuracy": 0.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_planted": 24.0,
            "body_twist_aim_planted": 6.0,
            "recoil_aim_retention": 0.0,
            "recoil_posture_stability": 0.0,
            "muzzle_stability_at_shooting": 0.0,
            "feet_planted_static": 38.0,
            "feet_slide_static": -4.0,
            "base_xy_drift_l2": -6.0,
            "ang_vel_xy_l2": -1.2,
            "flat_orientation_l2": -0.2,
            "track_ang_vel_z_exp": 0.0,
            "stand_still": 0.0,
            "joint_pos_penalty": -0.5,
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
        # ~2000 iter：避免最短停留一满就连升导致 value 跟不上 / demote 来回
        min_steps_in_stage=48_000,
        promotion_reward_term="aim_alignment_exp",
        promotion_reward_ratio=0.18,
        min_mean_episode_length=1400.0,
        stable_checks_required=SHOOTING_HIGH_STAGE_PROMOTE_STABLE_CHECKS,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_EASY_RAD,
        co_rotate_root_yaw_at_reset=False,
        # ±1° 几何 miss≈1.75 m：过渡用较宽 std，避免 yaw→硬 aim 梯度骤断
        aim_lateral_miss_std_m=1.5,
        recoil_aim_std_m=0.60,
        twist_yaw_std_rad=0.12,
        reward_weights={
            "on_target_hit": 8.0,
            "aim_alignment_exp": 16.0,
            "muzzle_aim_accuracy": 5.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_planted": 14.0,
            "body_twist_aim_planted": 16.0,
            "recoil_aim_retention": 8.0,
            "recoil_posture_stability": 16.0,
            "muzzle_stability_at_shooting": 5.0,
            "feet_planted_static": 38.0,
            "feet_slide_static": -4.0,
            "base_xy_drift_l2": -6.0,
            "ang_vel_xy_l2": -1.2,
            "flat_orientation_l2": -0.2,
            "track_ang_vel_z_exp": 0.0,
            "stand_still": SHOOTING_TWIST_STAND_STILL_WEIGHT,
            "joint_pos_penalty": -0.5,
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
        # ~2500 iter：上一轮过短停留进下一阶段后易 demote
        min_steps_in_stage=60_000,
        promotion_reward_term="aim_alignment_exp",
        promotion_reward_ratio=0.18,
        min_mean_episode_length=1400.0,
        stable_checks_required=SHOOTING_HIGH_STAGE_PROMOTE_STABLE_CHECKS,
        target_azimuth_range=TARGET_AZIMUTH_RANGE_RAD,
        co_rotate_root_yaw_at_reset=False,
        aim_lateral_miss_std_m=1.0,
        recoil_aim_std_m=0.45,
        twist_yaw_std_rad=0.12,
        reward_weights={
            "on_target_hit": 9.5,
            "aim_alignment_exp": 17.5,
            "muzzle_aim_accuracy": 6.0,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_planted": 10.0,
            "body_twist_aim_planted": 18.0,
            "recoil_aim_retention": 9.0,
            "recoil_posture_stability": 17.0,
            "muzzle_stability_at_shooting": 5.5,
            "feet_planted_static": 38.0,
            "feet_slide_static": -4.0,
            "base_xy_drift_l2": -6.0,
            "ang_vel_xy_l2": -1.2,
            "flat_orientation_l2": -0.2,
            "track_ang_vel_z_exp": 0.0,
            "stand_still": SHOOTING_TWIST_STAND_STILL_WEIGHT,
            "joint_pos_penalty": -0.5,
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
# Play 默认使用最高难度课程（扭身瞄准 + 满后座，当前 40 N）
PLAY_DEFAULT_CURRICULUM_STAGE = SHOOTING_CURRICULUM_NUM_STAGES
# 阶段 14+ 与训练一致：每 reset 随机靶距/方位，不固定 demo 靶位
PLAY_TRAINING_MATCH_STAGE_MIN = 14


def _make_aim_only_stage(
    stage: int,
    name: str,
    *,
    azimuth_deg: float,
    co_rotate: bool,
    aim_std_m: float,
    aim_weight: float,
    hit_weight: float,
    muzzle_weight: float,
    feet_weight: float,
    yaw_hold: float,
    promote_term: str,
    promote_ratio: float,
    promote_aux_term: str = "",
    promote_aux_ratio: float = 0.0,
    min_steps: int,
    min_ep_len: float,
    stable_checks: int = 3,
) -> ShootingCurriculumStageCfg:
    """无后座瞄准阶段。azimuth_deg=0 表示靶在正前方。"""
    half = math.radians(azimuth_deg) if azimuth_deg > 0.0 else 0.0
    return ShootingCurriculumStageCfg(
        stage=stage,
        name=name,
        recoil_force_range=(0.0, 0.0),
        recoil_interval_s=RECOIL_INTERVAL_S,
        min_steps_in_stage=min_steps,
        promotion_reward_term=promote_term,
        promotion_reward_ratio=promote_ratio,
        promotion_aux_reward_term=promote_aux_term,
        promotion_aux_reward_ratio=promote_aux_ratio,
        min_mean_episode_length=min_ep_len,
        stable_checks_required=stable_checks,
        target_azimuth_range=(-half, half),
        co_rotate_root_yaw_at_reset=co_rotate,
        aim_lateral_miss_std_m=aim_std_m,
        stability_probe_force_range=(3.0, 8.0),
        reward_weights={
            "on_target_hit": hit_weight,
            "aim_alignment_exp": aim_weight,
            "muzzle_aim_accuracy": muzzle_weight,
            "aim_lateral_miss_l2": 0.0,
            "body_twist_aim_planted": 0.0,
            "root_yaw_hold_l2": yaw_hold,
            "recoil_aim_retention": 0.0,
            "recoil_posture_stability": 0.0,
            "muzzle_stability_at_shooting": 0.0,
            "feet_planted_static": feet_weight,
            "feet_slide_static": -4.0,
            "base_xy_drift_l2": -4.0,
            "stand_still": -2.0,
            "joint_pos_penalty": -1.0,
            "flat_orientation_l2": -0.2,
            "ang_vel_xy_l2": -0.5 if stage > 1 else Q25_ANG_VEL_XY_L2_WEIGHT,
            "action_rate_l2": -0.10,
            "joint_acc_l2": Q25_CURRICULUM_JOINT_ACC_L2_WEIGHT,
            "upward": 2.0,
        },
    )


# 瞄准项目专用课程（后座恒为 0）。不插入主课程，避免把 Hold/Shoot/Twist 的阶段号整体后移。
# 1 站稳 → 2–3 正前方由宽到严 → 4–6 共转方位角 1°/2°/2.5° → 7 同一方位角把瞄准核收到 0.18 m。
SHOOTING_AIM_CURRICULUM_STAGES: tuple[ShootingCurriculumStageCfg, ...] = (
    _make_aim_only_stage(
        1,
        "stand_no_recoil",
        azimuth_deg=0.0,
        co_rotate=False,
        aim_std_m=0.80,
        aim_weight=14.0,
        hit_weight=4.0,
        muzzle_weight=4.0,
        feet_weight=38.0,
        yaw_hold=-0.8,
        promote_term="feet_planted_static",
        promote_ratio=0.45,
        min_steps=20_000,
        min_ep_len=800.0,
    ),
    _make_aim_only_stage(
        2,
        "aim_front_wide",
        azimuth_deg=0.0,
        co_rotate=False,
        aim_std_m=0.80,
        aim_weight=22.0,
        hit_weight=6.0,
        muzzle_weight=4.0,
        feet_weight=36.0,
        yaw_hold=-1.0,
        promote_term="aim_alignment_exp",
        promote_ratio=0.12,
        min_steps=16_000,
        min_ep_len=1000.0,
    ),
    _make_aim_only_stage(
        3,
        "aim_front",
        azimuth_deg=0.0,
        co_rotate=False,
        aim_std_m=0.45,
        aim_weight=28.0,
        hit_weight=8.0,
        muzzle_weight=6.0,
        feet_weight=34.0,
        yaw_hold=-1.5,
        promote_term="aim_alignment_exp",
        promote_ratio=0.18,
        promote_aux_term="on_target_hit",
        promote_aux_ratio=0.04,
        min_steps=18_000,
        min_ep_len=1200.0,
    ),
    _make_aim_only_stage(
        4,
        "aim_az_1deg",
        azimuth_deg=1.0,
        co_rotate=True,
        aim_std_m=0.45,
        aim_weight=30.0,
        hit_weight=10.0,
        muzzle_weight=6.0,
        feet_weight=34.0,
        yaw_hold=-2.0,
        promote_term="aim_alignment_exp",
        promote_ratio=0.20,
        promote_aux_term="on_target_hit",
        promote_aux_ratio=0.05,
        min_steps=18_000,
        min_ep_len=1200.0,
    ),
    _make_aim_only_stage(
        5,
        "aim_az_2deg",
        azimuth_deg=2.0,
        co_rotate=True,
        aim_std_m=0.35,
        aim_weight=32.0,
        hit_weight=12.0,
        muzzle_weight=8.0,
        feet_weight=32.0,
        yaw_hold=-2.5,
        promote_term="aim_alignment_exp",
        promote_ratio=0.24,
        promote_aux_term="on_target_hit",
        promote_aux_ratio=0.06,
        min_steps=20_000,
        min_ep_len=1200.0,
    ),
    _make_aim_only_stage(
        6,
        "aim_az_full",
        azimuth_deg=2.5,
        co_rotate=True,
        aim_std_m=0.30,
        aim_weight=34.0,
        hit_weight=12.0,
        muzzle_weight=8.0,
        feet_weight=32.0,
        yaw_hold=-2.5,
        promote_term="aim_alignment_exp",
        promote_ratio=0.28,
        promote_aux_term="on_target_hit",
        promote_aux_ratio=0.08,
        min_steps=20_000,
        min_ep_len=1200.0,
    ),
    _make_aim_only_stage(
        7,
        "aim_tight",
        azimuth_deg=2.5,
        co_rotate=True,
        aim_std_m=0.18,
        aim_weight=36.0,
        hit_weight=16.0,
        muzzle_weight=10.0,
        feet_weight=32.0,
        yaw_hold=-3.0,
        promote_term="aim_alignment_exp",
        promote_ratio=0.40,
        promote_aux_term="on_target_hit",
        promote_aux_ratio=0.15,
        min_steps=24_000,
        min_ep_len=1300.0,
        stable_checks=5,
    ),
)
SHOOTING_AIM_MAX_STAGE = len(SHOOTING_AIM_CURRICULUM_STAGES)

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

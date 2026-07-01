# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""射击稳定性多阶段课程：后座力从 0 逐步增至满负荷。"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from isaaclab.envs import ManagerBasedRLEnv

from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
    CURRICULUM_DEMOTE_FLOOR_STAGE14,
    CURRICULUM_DEMOTE_FLOOR_STAGE_MAIN,
    CURRICULUM_DEMOTE_FLOOR_STAGE_RECOIL_HIGH,
    CURRICULUM_DEMOTE_FLOOR_STAGE_TWIST,
    CURRICULUM_HIGH_STAGE_DEMOTE_MEAN_EP_LEN,
    CURRICULUM_HIGH_STAGE_DEMOTE_START,
    CURRICULUM_MAX_DEMOTES_PER_ITER,
    CURRICULUM_RECOIL_DEMOTE_START,
    CURRICULUM_DEMOTE_MEAN_EP_LEN,
    CURRICULUM_DEMOTE_STABLE_CHECKS,
    CURRICULUM_EARLY_STAGE_DEMOTE_MAX,
    CURRICULUM_EARLY_STAGE_DEMOTE_STABLE_CHECKS,
    CURRICULUM_RESET_MEAN_EP_LEN,
    SHOOTING_CURRICULUM_NUM_STAGES,
    SHOOTING_CURRICULUM_STAGES,
    SHOOTING_CURRICULUM_STEPS_PER_ITER,
    SHOOTING_FINETUNE_MIN_STAGE,
    SHOOTING_MAIN_TRAIN_MAX_STAGE,
    ShootingCurriculumStageCfg,
)


def _get_curriculum_limits(env: ManagerBasedRLEnv) -> tuple[int, int, int]:
    """返回 (起始阶段, 最低回退阶段, 最高晋级阶段)。"""
    cfg = getattr(env, "cfg", None)
    start_stage = int(getattr(cfg, "shooting_curriculum_start_stage", 1) if cfg is not None else 1)
    min_stage = int(getattr(cfg, "shooting_curriculum_min_stage", 1) if cfg is not None else 1)
    max_stage = int(
        getattr(cfg, "shooting_train_max_stage", SHOOTING_MAIN_TRAIN_MAX_STAGE) if cfg is not None else SHOOTING_MAIN_TRAIN_MAX_STAGE
    )
    max_stage = int(max(1, min(max_stage, SHOOTING_CURRICULUM_NUM_STAGES)))
    start_stage = int(max(1, min(start_stage, max_stage)))
    min_stage = int(max(1, min(min_stage, max_stage)))
    return start_stage, min_stage, max_stage


def _get_stage_cfg(stage: int) -> ShootingCurriculumStageCfg:
    idx = max(0, min(stage - 1, SHOOTING_CURRICULUM_NUM_STAGES - 1))
    return SHOOTING_CURRICULUM_STAGES[idx]


def _curriculum_iter_id(env: ManagerBasedRLEnv) -> int:
    """与 TensorBoard step 对齐的 RL iteration 编号（common_step_counter // steps_per_iter）。"""
    return int(getattr(env, "common_step_counter", 0)) // max(SHOOTING_CURRICULUM_STEPS_PER_ITER, 1)


def _demote_budget_remaining(env: ManagerBasedRLEnv) -> int:
    """本 RL iteration 内剩余可 demote 次数。"""
    if CURRICULUM_MAX_DEMOTES_PER_ITER <= 0:
        return 1
    cur_iter = _curriculum_iter_id(env)
    used = int(getattr(env, "_shooting_demotes_this_iter", 0))
    if getattr(env, "_shooting_demote_iter_id", -1) != cur_iter:
        used = 0
    return max(0, CURRICULUM_MAX_DEMOTES_PER_ITER - used)


def _record_demote_this_iter(env: ManagerBasedRLEnv) -> None:
    cur_iter = _curriculum_iter_id(env)
    if getattr(env, "_shooting_demote_iter_id", -1) != cur_iter:
        env._shooting_demote_iter_id = cur_iter
        env._shooting_demotes_this_iter = 0
    env._shooting_demotes_this_iter = int(getattr(env, "_shooting_demotes_this_iter", 0)) + 1


def _demote_stable_checks_required(stage: int) -> int:
    """阶段 2–3 需更多连续低 ep_len 才 demote，降低 reset 批次抖动误触发。"""
    if stage <= CURRICULUM_EARLY_STAGE_DEMOTE_MAX:
        return CURRICULUM_EARLY_STAGE_DEMOTE_STABLE_CHECKS
    if stage >= CURRICULUM_HIGH_STAGE_DEMOTE_START:
        return 1
    return CURRICULUM_DEMOTE_STABLE_CHECKS


def _demote_target_stage(env: ManagerBasedRLEnv, stage: int, mean_ep_len: float) -> int:
    """计算单次 demote 的目标阶段（含各段 floor 与严重塌陷规则）。"""
    _, min_stage, _ = _get_curriculum_limits(env)
    target_stage = max(stage - 1, min_stage)
    if min_stage >= SHOOTING_FINETUNE_MIN_STAGE:
        target_stage = max(target_stage, SHOOTING_FINETUNE_MIN_STAGE)
    elif stage >= 15:
        target_stage = max(target_stage, CURRICULUM_DEMOTE_FLOOR_STAGE_TWIST)
    elif stage == 14:
        target_stage = max(target_stage, CURRICULUM_DEMOTE_FLOOR_STAGE14)
    elif stage >= CURRICULUM_DEMOTE_FLOOR_STAGE_RECOIL_HIGH:
        target_stage = max(target_stage, CURRICULUM_DEMOTE_FLOOR_STAGE_RECOIL_HIGH)
    elif stage >= CURRICULUM_DEMOTE_FLOOR_STAGE_MAIN:
        target_stage = max(target_stage, CURRICULUM_DEMOTE_FLOOR_STAGE_MAIN)
    # 严重塌陷：不低于阶段 floor，避免 Stage 2+ 奖励切换引发 value 雪崩
    if (
        stage < CURRICULUM_DEMOTE_FLOOR_STAGE_RECOIL_HIGH
        and target_stage <= 3
        and mean_ep_len < CURRICULUM_RESET_MEAN_EP_LEN
    ):
        collapse_floor = 1
        if stage >= CURRICULUM_DEMOTE_FLOOR_STAGE_MAIN:
            collapse_floor = CURRICULUM_DEMOTE_FLOOR_STAGE_MAIN
        target_stage = collapse_floor
    return int(target_stage)


def _set_reward_weight(env: ManagerBasedRLEnv, term_name: str, weight: float) -> None:
    if term_name not in env.reward_manager.active_terms:
        return
    term_cfg = env.reward_manager.get_term_cfg(term_name)
    term_cfg.weight = weight
    env.reward_manager.set_term_cfg(term_name, term_cfg)


def _get_reward_weight(env: ManagerBasedRLEnv, term_name: str) -> float | None:
    if term_name not in env.reward_manager.active_terms:
        return None
    return float(env.reward_manager.get_term_cfg(term_name).weight)


def _format_reward_weights_debug(env: ManagerBasedRLEnv, term_names: tuple[str, ...]) -> str:
    parts: list[str] = []
    for term_name in term_names:
        weight = _get_reward_weight(env, term_name)
        parts.append(f"{term_name}={'N/A' if weight is None else f'{weight:g}'}")
    return " | ".join(parts)


def _promotion_term_ready(
    env: ManagerBasedRLEnv,
    reset_ids: torch.Tensor,
    term_name: str,
    ratio: float,
) -> bool:
    """Episode_Reward/term 的 rate/weight ≈ 该项无权重均值；大于 ratio 视为达标。"""
    if ratio <= 0.0:
        return True
    if term_name not in env.reward_manager.active_terms:
        return False
    if term_name not in env.reward_manager._episode_sums:
        return False
    term_cfg = env.reward_manager.get_term_cfg(term_name)
    episode_sums = env.reward_manager._episode_sums[term_name][reset_ids]
    mean_reward_rate = torch.mean(episode_sums).item() / max(env.max_episode_length_s, 1e-6)
    weight = max(abs(term_cfg.weight), 1e-6)
    return (mean_reward_rate / weight) > ratio


def _promotion_ready(env: ManagerBasedRLEnv, reset_ids: torch.Tensor, cfg: ShootingCurriculumStageCfg) -> bool:
    if not _promotion_term_ready(env, reset_ids, cfg.promotion_reward_term, cfg.promotion_reward_ratio):
        return False
    if cfg.promotion_aux_reward_term:
        return _promotion_term_ready(
            env, reset_ids, cfg.promotion_aux_reward_term, cfg.promotion_aux_reward_ratio
        )
    return True


def _set_reward_param(env: ManagerBasedRLEnv, term_name: str, param_key: str, value: float) -> None:
    if term_name not in env.reward_manager.active_terms:
        return
    term_cfg = env.reward_manager.get_term_cfg(term_name)
    if param_key not in term_cfg.params:
        return
    term_cfg.params[param_key] = value
    env.reward_manager.set_term_cfg(term_name, term_cfg)


def _apply_stage_aim_std(env: ManagerBasedRLEnv, cfg: ShootingCurriculumStageCfg) -> None:
    """按阶段收紧横向脱靶指数核（单位：米）。"""
    aim_std = cfg.aim_lateral_miss_std_m
    _set_reward_param(env, "aim_alignment_exp", "std", aim_std)
    _set_reward_param(env, "muzzle_aim_accuracy", "std", aim_std * 0.85)
    _set_reward_param(env, "body_twist_aim_planted", "aim_std", aim_std)
    _set_reward_param(env, "recoil_aim_retention", "aim_std", cfg.recoil_aim_std_m)
    _set_reward_param(env, "body_twist_planted", "yaw_std", cfg.twist_yaw_std_rad)
    _set_reward_param(env, "body_twist_motion_planted", "yaw_rate_std", cfg.twist_motion_yaw_rate_std_rad)
    _set_reward_param(env, "body_twist_motion_planted", "yaw_rate_cap", cfg.twist_motion_yaw_rate_cap_rad_s)


def _recoil_event_exists(env: ManagerBasedRLEnv) -> bool:
    if not hasattr(env, "event_manager") or env.event_manager is None:
        return False
    for terms in env.event_manager.active_terms.values():
        if "trigger_shooting_recoil" in terms:
            return True
    return False


def _normalize_reset_env_ids(
    env_ids: Sequence[int] | torch.Tensor,
    device: torch.device,
) -> torch.Tensor | None:
    """Return env indices that finished an episode and are about to reset."""
    if env_ids is None or isinstance(env_ids, slice):
        return None
    if isinstance(env_ids, torch.Tensor):
        if env_ids.numel() == 0:
            return None
        return env_ids.reshape(-1).to(device=device)
    if len(env_ids) == 0:
        return None
    return torch.as_tensor(list(env_ids), dtype=torch.long, device=device)


def _set_recoil_event_interval(env: ManagerBasedRLEnv, interval_s: tuple[float, float]) -> None:
    if not _recoil_event_exists(env):
        return
    term_cfg = env.event_manager.get_term_cfg("trigger_shooting_recoil")
    term_cfg.interval_range_s = interval_s
    env.event_manager.set_term_cfg("trigger_shooting_recoil", term_cfg)


def apply_shooting_curriculum_stage(env: ManagerBasedRLEnv, stage: int) -> None:
    """应用指定课程阶段（1 … NUM_STAGES）。"""
    stage = int(max(1, min(stage, SHOOTING_CURRICULUM_NUM_STAGES)))
    cfg = _get_stage_cfg(stage)

    env.shooting_curriculum_stage = stage
    env.shooting_recoil_force_range = cfg.recoil_force_range
    env.shooting_robot_yaw_range = cfg.robot_yaw_range
    env.shooting_target_azimuth_range = cfg.target_azimuth_range
    az_lo, az_hi = cfg.target_azimuth_range
    env.shooting_co_rotate_root_yaw = cfg.co_rotate_root_yaw_at_reset
    env.shooting_preshape_hip_twist = (az_hi - az_lo) > 1e-6 and not env.shooting_co_rotate_root_yaw
    low, high = cfg.recoil_force_range
    env.shooting_recoil_enabled = high > 0.0 or low > 0.0

    from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
        SHOOTING_BASE_STABILITY_REWARDS,
        SHOOTING_STAGE_OVERLAY_REWARD_TERMS,
    )

    for term_name, weight in SHOOTING_BASE_STABILITY_REWARDS.items():
        _set_reward_weight(env, term_name, weight)

    for term_name in SHOOTING_STAGE_OVERLAY_REWARD_TERMS:
        _set_reward_weight(env, term_name, 0.0)

    for term_name, weight in cfg.reward_weights.items():
        _set_reward_weight(env, term_name, weight)

    _apply_stage_aim_std(env, cfg)
    _set_recoil_event_interval(env, cfg.recoil_interval_s)

    prev_stage = getattr(env, "_shooting_last_applied_stage", None)
    if prev_stage != stage:
        env._shooting_last_applied_stage = stage
        env.shooting_stage_enter_step = getattr(env, "common_step_counter", 0)
        env._stage_stable_checks = 0
        env._demote_stable_checks = 0
        if not env.shooting_recoil_enabled:
            recoil_desc = "无"
        elif abs(cfg.recoil_force_range[0] - cfg.recoil_force_range[1]) <= 1e-6:
            recoil_desc = f"{cfg.recoil_force_range[0]:.0f} N（固定 -X 方向）"
        else:
            recoil_desc = (
                f"{cfg.recoil_force_range[0]:.0f}~{cfg.recoil_force_range[1]:.0f} N（固定 -X 方向）"
            )
        az_lo, az_hi = cfg.target_azimuth_range
        az_desc = ""
        if az_lo != 0.0 or az_hi != 0.0:
            az_desc = f" | 靶方位角偏差: {math.degrees(az_lo):.1f}°~{math.degrees(az_hi):.1f}°"
        co_desc = " | reset共转yaw" if env.shooting_co_rotate_root_yaw else " | 需关节扭身"
        weight_debug = _format_reward_weights_debug(
            env,
            (
                "aim_alignment_exp",
                "feet_planted_static",
                "ang_vel_xy_l2",
                "body_twist_motion_planted",
            ),
        )
        print(
            f"[ShootingCurriculum] >>> 阶段 {stage}/{SHOOTING_CURRICULUM_NUM_STAGES} "
            f"({cfg.name}) | 后座力: {recoil_desc}{az_desc}{co_desc} "
            f"| aim_std={cfg.aim_lateral_miss_std_m:.2f}m <<<",
            flush=True,
        )
        print(f"[ShootingCurriculum]     奖励权重: {weight_debug}", flush=True)
        if cfg.promotion_aux_reward_term:
            print(
                f"[ShootingCurriculum]     晋级双门槛: {cfg.promotion_reward_term}>{cfg.promotion_reward_ratio:g} "
                f"且 {cfg.promotion_aux_reward_term}>{cfg.promotion_aux_reward_ratio:g}",
                flush=True,
            )


def _maybe_demote_curriculum(env: ManagerBasedRLEnv, reset_ids: torch.Tensor, stage: int) -> int:
    """episode 变短时先退一级；严重塌陷时退回阶段 1。"""
    if stage <= 1:
        env._demote_stable_checks = 0
        return stage

    if _demote_budget_remaining(env) <= 0:
        return stage

    mean_ep_len = torch.mean(env.episode_length_buf[reset_ids].float()).item()
    if stage >= CURRICULUM_HIGH_STAGE_DEMOTE_START or stage >= CURRICULUM_RECOIL_DEMOTE_START:
        demote_threshold = CURRICULUM_HIGH_STAGE_DEMOTE_MEAN_EP_LEN
    else:
        demote_threshold = CURRICULUM_DEMOTE_MEAN_EP_LEN
    if mean_ep_len >= demote_threshold:
        env._demote_stable_checks = 0
        return stage

    env._demote_stable_checks = getattr(env, "_demote_stable_checks", 0) + 1
    checks_required = _demote_stable_checks_required(stage)
    if env._demote_stable_checks < checks_required:
        return stage

    target_stage = _demote_target_stage(env, stage, mean_ep_len)
    if target_stage >= stage:
        env._demote_stable_checks = 0
        return stage

    print(
        f"[ShootingCurriculum] !!! 健康回退: mean_ep_len={mean_ep_len:.0f} < {demote_threshold:.0f} "
        f"(checks {env._demote_stable_checks}/{checks_required}) "
        f"→ 阶段 {stage} 回退到 {target_stage}",
        flush=True,
    )
    _record_demote_this_iter(env)
    apply_shooting_curriculum_stage(env, target_stage)
    return target_stage


def shooting_progressive_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
) -> float:
    """多阶段渐进课程：达标后自动晋级，后座力逐级加大。

    各阶段门槛见 ``constants.SHOOTING_CURRICULUM_STAGES``。
    TensorBoard 记录 ``Curriculum/progressive_shooting``（当前阶段编号）。

    与 velocity/command_levels 一致：仅在 episode 结束的 env 上评估，
    使用 ``reward_manager._episode_sums[env_ids]``（在 reset 清零之前读取）。
    """
    start_stage, _, max_stage = _get_curriculum_limits(env)
    if not hasattr(env, "shooting_curriculum_stage"):
        apply_shooting_curriculum_stage(env, start_stage)

    stage = int(env.shooting_curriculum_stage)
    if stage >= max_stage:
        return float(stage)

    reset_ids = _normalize_reset_env_ids(env_ids, env.device)
    if reset_ids is None:
        return float(stage)

    stage = _maybe_demote_curriculum(env, reset_ids, stage)
    if stage >= max_stage:
        return float(stage)

    cfg = _get_stage_cfg(stage)
    steps_in_stage = env.common_step_counter - getattr(env, "shooting_stage_enter_step", 0)
    if steps_in_stage < cfg.min_steps_in_stage:
        env._stage_stable_checks = 0
        return float(stage)

    mean_ep_len = torch.mean(env.episode_length_buf[reset_ids].float()).item()
    if mean_ep_len < cfg.min_mean_episode_length:
        env._stage_stable_checks = 0
        return float(stage)

    reward_ready = cfg.promotion_reward_ratio <= 0.0
    if not reward_ready:
        reward_ready = _promotion_ready(env, reset_ids, cfg)

    if reward_ready:
        env._stage_stable_checks = getattr(env, "_stage_stable_checks", 0) + 1
    else:
        env._stage_stable_checks = 0

    if env._stage_stable_checks >= cfg.stable_checks_required:
        next_stage = min(stage + 1, max_stage)
        if next_stage > stage:
            apply_shooting_curriculum_stage(env, next_stage)
            return float(next_stage)

    return float(stage)


# 兼容旧名称
shooting_two_stage_curriculum = shooting_progressive_curriculum

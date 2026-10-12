# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""射击稳定性多阶段课程：后座力从 0 逐步增至满负荷。"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from isaaclab.envs import ManagerBasedRLEnv

from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
    CURRICULUM_COLLAPSE_EP_LEN_EMA,
    CURRICULUM_COLLAPSE_ESCAPE_STABLE_CHECKS,
    CURRICULUM_COLLAPSE_SHORT_EP_FRACTION,
    CURRICULUM_DEMOTE_COOLDOWN_ENV_STEPS,
    CURRICULUM_DEMOTE_EP_LEN_EMA_BETA,
    CURRICULUM_DEMOTE_FLOOR_STAGE14,
    CURRICULUM_DEMOTE_FLOOR_STAGE_ACTIVE_AIM,
    CURRICULUM_DEMOTE_FLOOR_STAGE_MAIN,
    CURRICULUM_DEMOTE_FLOOR_STAGE_RECOIL_HIGH,
    CURRICULUM_DEMOTE_FLOOR_STAGE_RECOIL_TWIST,
    CURRICULUM_DEMOTE_PEAK_STAGE_RECOIL_TWIST,
    CURRICULUM_DEMOTE_SHORT_EP_FRACTION,
    CURRICULUM_HIGH_STAGE_DEMOTE_MEAN_EP_LEN,
    CURRICULUM_HIGH_STAGE_DEMOTE_STABLE_CHECKS,
    CURRICULUM_HIGH_STAGE_DEMOTE_START,
    CURRICULUM_MAX_DEMOTES_PER_ITER,
    CURRICULUM_RECOIL_DEMOTE_START,
    CURRICULUM_DEMOTE_MEAN_EP_LEN,
    CURRICULUM_DEMOTE_STABLE_CHECKS,
    CURRICULUM_EARLY_STAGE_DEMOTE_MAX,
    CURRICULUM_EARLY_STAGE_DEMOTE_STABLE_CHECKS,
    CURRICULUM_RESET_MEAN_EP_LEN,
    SHOOTING_AIM_CURRICULUM_STAGES,
    SHOOTING_CURRICULUM_STAGES,
    SHOOTING_SHOOT_CURRICULUM_STAGES,
    SHOOTING_SHOOT_HARD_START_STAGE,
    SHOOTING_CURRICULUM_STEPS_PER_ITER,
    SHOOTING_FINETUNE_MIN_STAGE,
    SHOOTING_MAIN_TRAIN_MAX_STAGE,
    SHOOTING_TWIST_STAND_STILL_START_STAGE,
    SHOOTING_TWIST_STAND_STILL_WEIGHT,
    SHOOTING_TWIST_START_STAGE,
    ShootingCurriculumStageCfg,
)


def _curriculum_stages(env: ManagerBasedRLEnv | None) -> tuple[ShootingCurriculumStageCfg, ...]:
    """瞄准项目用独立的无后座课程表，其它项目用 1–30 主课程。"""
    cfg = getattr(env, "cfg", None) if env is not None else None
    if cfg is not None and getattr(cfg, "shooting_use_aim_curriculum", False):
        return SHOOTING_AIM_CURRICULUM_STAGES
    if cfg is not None and getattr(cfg, "shooting_use_shoot_curriculum", False):
        return SHOOTING_SHOOT_CURRICULUM_STAGES
    return SHOOTING_CURRICULUM_STAGES


def _get_curriculum_limits(env: ManagerBasedRLEnv) -> tuple[int, int, int]:
    """返回 (起始阶段, 最低回退阶段, 最高晋级阶段)。"""
    cfg = getattr(env, "cfg", None)
    table_len = len(_curriculum_stages(env))
    start_stage = int(getattr(cfg, "shooting_curriculum_start_stage", 1) if cfg is not None else 1)
    min_stage = int(getattr(cfg, "shooting_curriculum_min_stage", 1) if cfg is not None else 1)
    max_stage = int(
        getattr(cfg, "shooting_train_max_stage", SHOOTING_MAIN_TRAIN_MAX_STAGE) if cfg is not None else SHOOTING_MAIN_TRAIN_MAX_STAGE
    )
    max_stage = int(max(1, min(max_stage, table_len)))
    start_stage = int(max(1, min(start_stage, max_stage)))
    min_stage = int(max(1, min(min_stage, max_stage)))
    return start_stage, min_stage, max_stage


def _get_stage_cfg(stage: int, env: ManagerBasedRLEnv | None = None) -> ShootingCurriculumStageCfg:
    table = _curriculum_stages(env)
    idx = max(0, min(stage - 1, len(table) - 1))
    return table[idx]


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
    """阶段 2–3 / 15+ 需更多连续坏批次才 demote，降低 reset 批次抖动误触发。"""
    if stage <= CURRICULUM_EARLY_STAGE_DEMOTE_MAX:
        return CURRICULUM_EARLY_STAGE_DEMOTE_STABLE_CHECKS
    if stage >= CURRICULUM_HIGH_STAGE_DEMOTE_START:
        return CURRICULUM_HIGH_STAGE_DEMOTE_STABLE_CHECKS
    return CURRICULUM_DEMOTE_STABLE_CHECKS


def _demote_threshold_for_stage(stage: int) -> float:
    if stage >= CURRICULUM_HIGH_STAGE_DEMOTE_START or stage >= CURRICULUM_RECOIL_DEMOTE_START:
        return CURRICULUM_HIGH_STAGE_DEMOTE_MEAN_EP_LEN
    return CURRICULUM_DEMOTE_MEAN_EP_LEN


def _update_demote_health_stats(
    env: ManagerBasedRLEnv, reset_ids: torch.Tensor, demote_threshold: float
) -> tuple[float, float, float]:
    """更新 demote 用健康统计。

    返回 (batch_mean_ep_len, short_ep_fraction, ep_len_ema)。
    短 episode 更常进入 reset_ids，故 demote 不能只看 batch 均值。
    """
    ep_lens = env.episode_length_buf[reset_ids].float()
    batch_mean = float(torch.mean(ep_lens).item())
    short_frac = float(torch.mean((ep_lens < demote_threshold).float()).item())
    beta = CURRICULUM_DEMOTE_EP_LEN_EMA_BETA
    prev = getattr(env, "_shooting_ep_len_ema", None)
    ema = batch_mean if prev is None else (beta * float(prev) + (1.0 - beta) * batch_mean)
    env._shooting_ep_len_ema = ema
    env._shooting_last_short_ep_frac = short_frac
    return batch_mean, short_frac, ema


def _demote_cooldown_active(env: ManagerBasedRLEnv) -> bool:
    until = int(getattr(env, "_shooting_demote_cooldown_until_step", 0))
    return int(getattr(env, "common_step_counter", 0)) < until


def _arm_demote_cooldown(env: ManagerBasedRLEnv) -> None:
    now = int(getattr(env, "common_step_counter", 0))
    env._shooting_demote_cooldown_until_step = now + int(CURRICULUM_DEMOTE_COOLDOWN_ENV_STEPS)


def _is_severe_collapse(ep_len_ema: float, short_frac: float) -> bool:
    """几乎全体摔倒：允许绕过峰值 floor，退回 15 学站稳。"""
    return ep_len_ema < CURRICULUM_COLLAPSE_EP_LEN_EMA and short_frac >= CURRICULUM_COLLAPSE_SHORT_EP_FRACTION


def _demote_target_stage(
    env: ManagerBasedRLEnv,
    stage: int,
    mean_ep_len: float,
    *,
    severe_collapse: bool = False,
) -> int:
    """计算单次 demote 的目标阶段（含各段 floor、峰值 floor 与严重塌陷规则）。"""
    _, min_stage, _ = _get_curriculum_limits(env)
    target_stage = max(stage - 1, min_stage)
    cfg = getattr(env, "cfg", None)
    if cfg is not None and getattr(cfg, "shooting_use_shoot_curriculum", False):
        # 难姿态段失败时留在难姿态的最低后座，不退回「容易姿态 + 22 N」。
        if stage >= SHOOTING_SHOOT_HARD_START_STAGE:
            target_stage = max(target_stage, SHOOTING_SHOOT_HARD_START_STAGE)
        return int(target_stage)
    peak_stage = int(getattr(env, "_shooting_peak_stage", stage))
    if min_stage >= SHOOTING_FINETUNE_MIN_STAGE:
        target_stage = max(target_stage, SHOOTING_FINETUNE_MIN_STAGE)
    elif severe_collapse and stage > CURRICULUM_DEMOTE_FLOOR_STAGE_ACTIVE_AIM:
        # 塌缩逃生：忽略 peak floor=16，允许退到 15
        target_stage = max(target_stage, CURRICULUM_DEMOTE_FLOOR_STAGE_ACTIVE_AIM)
    elif peak_stage >= CURRICULUM_DEMOTE_PEAK_STAGE_RECOIL_TWIST:
        # 到过 18+ 后不再打回 15，避免连锁洗掉后座瞄准
        target_stage = max(target_stage, CURRICULUM_DEMOTE_FLOOR_STAGE_RECOIL_TWIST)
    elif stage >= CURRICULUM_HIGH_STAGE_DEMOTE_START:
        # 一旦进入主动瞄准（15+），不再打回 14，避免 14↔15 横跳洗掉瞄准学习
        target_stage = max(target_stage, CURRICULUM_DEMOTE_FLOOR_STAGE_ACTIVE_AIM)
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
    _set_reward_param(env, "body_twist_motion_planted", "base_vel_std", cfg.twist_motion_base_vel_std_ms)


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
    """应用指定课程阶段。瞄准项目用独立课程表，其它项目为 1 … NUM_STAGES。"""
    stage = int(max(1, min(stage, len(_curriculum_stages(env)))))
    cfg = _get_stage_cfg(stage, env)

    env.shooting_curriculum_stage = stage
    env._shooting_peak_stage = max(int(getattr(env, "_shooting_peak_stage", stage)), stage)
    env.shooting_recoil_force_range = cfg.recoil_force_range
    env.shooting_robot_yaw_range = cfg.robot_yaw_range
    env.shooting_target_azimuth_range = cfg.target_azimuth_range
    az_lo, az_hi = cfg.target_azimuth_range
    env.shooting_co_rotate_root_yaw = cfg.co_rotate_root_yaw_at_reset
    env.shooting_preshape_hip_twist = (az_hi - az_lo) > 1e-6 and not env.shooting_co_rotate_root_yaw
    low, high = cfg.recoil_force_range
    env.shooting_recoil_enabled = high > 0.0 or low > 0.0
    env.shooting_pose_bin = cfg.pose_bin
    env.shooting_probe_force_range = cfg.stability_probe_force_range
    env.shooting_probe_enabled = cfg.stability_probe_force_range[1] > 0.0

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

    # 扭身瞄准阶段（14+）：解除零速偏航压制，避免"冻住不动"成为最优
    # 阶段 14–15：stand_still=0（扭胯学 yaw 时关节偏离默认很大）；16+ 再轻微抑制
    use_main_curriculum = not (
        getattr(getattr(env, "cfg", None), "shooting_use_aim_curriculum", False)
        or getattr(getattr(env, "cfg", None), "shooting_use_shoot_curriculum", False)
    )
    if use_main_curriculum and stage >= SHOOTING_TWIST_START_STAGE:
        _set_reward_weight(env, "track_ang_vel_z_exp", 0.0)
        if stage >= SHOOTING_TWIST_STAND_STILL_START_STAGE:
            _set_reward_weight(env, "stand_still", SHOOTING_TWIST_STAND_STILL_WEIGHT)
        else:
            _set_reward_weight(env, "stand_still", 0.0)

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
        if env.shooting_probe_enabled:
            probe_lo, probe_hi = cfg.stability_probe_force_range
            recoil_desc += f" | 水平扰动 {probe_lo:.0f}~{probe_hi:.0f} N/0.2s"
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
            f"[ShootingCurriculum] >>> 阶段 {stage}/{len(_curriculum_stages(env))} "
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
    """健康变差时退一级；用短 episode 比例 + EMA，避免少数摔倒主导 reset 批造成假 demote。"""
    if stage <= 1:
        env._demote_stable_checks = 0
        return stage

    if _demote_budget_remaining(env) <= 0:
        return stage

    demote_threshold = _demote_threshold_for_stage(stage)
    batch_mean, short_frac, ep_len_ema = _update_demote_health_stats(env, reset_ids, demote_threshold)
    severe_collapse = _is_severe_collapse(ep_len_ema, short_frac)

    # 普通 demote 遵守冷却；主课程的严重塌缩可逃生（绕过冷却与峰值 floor）。
    # 射击课程没有阶段地板，塌缩若绕过冷却，会从 16 N 一档一档退到 2 N。
    use_shoot = bool(getattr(getattr(env, "cfg", None), "shooting_use_shoot_curriculum", False))
    if _demote_cooldown_active(env) and (use_shoot or not severe_collapse):
        return stage

    if severe_collapse:
        is_bad_batch = True
        checks_required = CURRICULUM_COLLAPSE_ESCAPE_STABLE_CHECKS
    else:
        # 坏批次：短 episode 占比过高，且平滑后的 ep_len 也低于门槛
        is_bad_batch = short_frac >= CURRICULUM_DEMOTE_SHORT_EP_FRACTION and ep_len_ema < demote_threshold
        checks_required = _demote_stable_checks_required(stage)

    if not is_bad_batch:
        env._demote_stable_checks = 0
        return stage

    env._demote_stable_checks = getattr(env, "_demote_stable_checks", 0) + 1
    if env._demote_stable_checks < checks_required:
        return stage

    target_stage = _demote_target_stage(env, stage, batch_mean, severe_collapse=severe_collapse)
    if target_stage >= stage:
        env._demote_stable_checks = 0
        return stage

    peak_stage = int(getattr(env, "_shooting_peak_stage", stage))
    kind = "塌缩逃生" if severe_collapse else "健康回退"
    print(
        f"[ShootingCurriculum] !!! {kind}: short_frac={short_frac:.2f} "
        f"ema_ep_len={ep_len_ema:.0f} batch_mean={batch_mean:.0f} < {demote_threshold:.0f} "
        f"(checks {env._demote_stable_checks}/{checks_required}, peak={peak_stage}) "
        f"→ 阶段 {stage} 回退到 {target_stage}",
        flush=True,
    )
    _record_demote_this_iter(env)
    _arm_demote_cooldown(env)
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

    cfg = _get_stage_cfg(stage, env)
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

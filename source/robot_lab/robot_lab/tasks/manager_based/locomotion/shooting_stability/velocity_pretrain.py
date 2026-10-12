# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""从 locomotion/velocity Q25 checkpoint 部分迁移权重到 shooting 策略。"""

from __future__ import annotations

import glob
import os
import re
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from rsl_rl.runners import OnPolicyRunner

# velocity Q25 policy 观测顺序（rough/flat post_init 后：无 base_lin_vel、无 height_scan）
VELOCITY_Q25_POLICY_OBS_DIM = 45
# shooting Q25 policy 观测顺序
SHOOTING_Q25_POLICY_OBS_DIM = 52

# (velocity 列区间, shooting 列区间) — 首层 Linear 权重按列拷贝
_VEL_TO_SHOOT_INPUT_COLUMN_BLOCKS: tuple[tuple[slice, slice], ...] = (
    (slice(0, 3), slice(3, 6)),  # ang_vel
    (slice(3, 6), slice(6, 9)),  # projected_gravity
    (slice(6, 9), slice(9, 12)),  # velocity_commands
    (slice(9, 21), slice(12, 24)),  # joint_pos
    (slice(21, 33), slice(24, 36)),  # joint_vel
    (slice(33, 45), slice(36, 48)),  # last_action
)


def find_latest_checkpoint(log_dir: str) -> str:
    """返回 log_dir 下 iteration 最大的 model_*.pt。"""
    paths = glob.glob(os.path.join(log_dir, "model_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No model_*.pt found under {log_dir}")

    def _iter_num(path: str) -> int:
        match = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
        return int(match.group(1)) if match else -1

    return max(paths, key=_iter_num)


def resolve_velocity_checkpoint(
    velocity_experiment: str,
    velocity_load_run: str | None,
    velocity_checkpoint: str | None,
    logs_root: str = "logs/rsl_rl",
) -> str:
    """解析 velocity checkpoint 绝对路径。"""
    from isaaclab_tasks.utils import get_checkpoint_path

    log_root = os.path.abspath(os.path.join(logs_root, velocity_experiment))
    if velocity_load_run is None or velocity_checkpoint is None:
        raise ValueError("velocity_load_run and velocity_checkpoint are required when loading a velocity checkpoint.")
    return get_checkpoint_path(log_root, velocity_load_run, velocity_checkpoint)


def apply_q25_shooting_obs_scales_aligned_with_velocity(env_cfg) -> None:
    """P1：shooting 与 velocity Q25 rough 的 policy/critic 观测 scale 对齐。"""
    for group_name in ("policy", "critic"):
        group = getattr(env_cfg.observations, group_name)
        if hasattr(group, "base_ang_vel") and group.base_ang_vel is not None:
            group.base_ang_vel.scale = 0.25
        if hasattr(group, "joint_vel") and group.joint_vel is not None:
            group.joint_vel.scale = 0.05
        if hasattr(group, "joint_pos") and group.joint_pos is not None:
            group.joint_pos.scale = 1.0


def _copy_input_layer_columns(
    dst_state: dict[str, torch.Tensor],
    src_state: dict[str, torch.Tensor],
    dst_weight_key: str,
    src_weight_key: str,
    blocks: tuple[tuple[slice, slice], ...],
) -> int:
    """按列块拷贝 MLP 首层权重；返回拷贝的列数。"""
    if dst_weight_key not in dst_state or src_weight_key not in src_state:
        return 0
    dst_w = dst_state[dst_weight_key]
    src_w = src_state[src_weight_key]
    if dst_w.ndim != 2 or src_w.ndim != 2:
        return 0
    copied = 0
    for src_sl, dst_sl in blocks:
        if src_sl.stop > src_w.shape[1] or dst_sl.stop > dst_w.shape[1]:
            continue
        dst_w[:, dst_sl] = src_w[:, src_sl].to(device=dst_w.device, dtype=dst_w.dtype)
        copied += dst_sl.stop - dst_sl.start
    dst_state[dst_weight_key] = dst_w
    return copied


def transfer_velocity_policy_to_shooting(
    shooting_runner: OnPolicyRunner,
    velocity_checkpoint_path: str,
    *,
    device: str | None = None,
) -> dict[str, int | str]:
    """将 velocity checkpoint 中可对齐的 actor/critic 权重写入 shooting runner（未写入优化器）。"""
    if device is None:
        device = shooting_runner.device
    loaded = torch.load(velocity_checkpoint_path, map_location=device, weights_only=False)
    src_state = loaded["model_state_dict"]
    dst_state = shooting_runner.alg.policy.state_dict()

    actor_cols = _copy_input_layer_columns(dst_state, src_state, "actor.0.weight", "actor.0.weight", _VEL_TO_SHOOT_INPUT_COLUMN_BLOCKS)
    critic_cols = _copy_input_layer_columns(dst_state, src_state, "critic.0.weight", "critic.0.weight", _VEL_TO_SHOOT_INPUT_COLUMN_BLOCKS)

    matched_keys = 0
    for key, dst_tensor in dst_state.items():
        if key in ("actor.0.weight", "critic.0.weight"):
            continue
        if key not in src_state:
            continue
        src_tensor = src_state[key]
        if tuple(dst_tensor.shape) != tuple(src_tensor.shape):
            continue
        dst_state[key] = src_tensor.to(device=dst_tensor.device, dtype=dst_tensor.dtype)
        matched_keys += 1

    shooting_runner.alg.policy.load_state_dict(dst_state, strict=True)
    return {
        "velocity_checkpoint": velocity_checkpoint_path,
        "actor_input_cols_copied": actor_cols,
        "critic_input_cols_copied": critic_cols,
        "other_matched_keys": matched_keys,
    }

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


# 计算关节位置相对于默认位置的偏移（排除轮子关节）
# 功能：计算机器人关节位置相对于默认位置的偏移，但强制将轮子关节的偏移置零，常用于轮腿机器人中仅关注腿部关节状态的场景。
# env：仿真环境实例（ManagerBasedEnv）。
# asset_cfg：机器人主体关节配置（指定需要计算偏移的关节，如腿部关节）。
# wheel_asset_cfg：轮子关节配置（指定需要被 “屏蔽” 的轮子关节）。

def joint_pos_rel_without_wheel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The joint positions of the asset w.r.t. the default joint positions.(Without the wheel joints)"""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]        # 1. 获取机器人资产（Articulation 表示有关节的机器人）
    joint_pos_rel = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]    # 2. 计算关节位置偏移：当前位置 - 默认位置（仅针对 asset_cfg 指定的关节）
    joint_pos_rel[:, wheel_asset_cfg.joint_ids] = 0      # 3. 将轮子关节的偏移强制置零（屏蔽轮子关节的影响）
    return joint_pos_rel      # 4. 返回处理后的偏移张量


# 生成基于时间的周期性相位张量（用于步态控制等周期性任务）
# 功能：生成基于 episode 时间的周期性相位张量，通常用于足式机器人的步态控制（如 trot、bounding 等周期性步态）。
# env：强化学习环境实例（ManagerBasedRLEnv）。
# cycle_time：周期时间（单位：秒），即完成一个完整运动周期所需的时间。
def phase(env: ManagerBasedRLEnv, cycle_time: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf") or env.episode_length_buf is None:
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)   # 1. 初始化 episode 步数计数器（若环境未初始化）
    phase = env.episode_length_buf[:, None] * env.step_dt / cycle_time      # 2. 计算相位：(当前步数 × 仿真步长) / 周期时间 → 取值在 [0, 1) 之间循环
    phase_tensor = torch.cat([torch.sin(2 * torch.pi * phase), torch.cos(2 * torch.pi * phase)], dim=-1)      # 3. 用正弦和余弦编码相位（避免 0→1 跳变的不连续性）
    return phase_tensor     # 4. 返回相位张量（shape: [num_envs, 2]）

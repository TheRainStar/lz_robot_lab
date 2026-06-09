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


def muzzle_aim_error(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("muzzle_ray_caster"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """枪口瞄准误差观测。
    
    计算射线与目标之间的瞄准误差，用于引导射击任务的强化学习。
    
    Args:
        env: 仿真环境实例。
        sensor_cfg: 枪口射线传感器配置。
        target_cfg: 目标配置。
    
    Returns:
        瞄准误差张量，shape: [num_envs, 1]。范围 [-1, 1]。
    """
    # 获取射线传感器和目标资产
    ray_caster = env.scene[sensor_cfg.name]
    target_asset = env.scene[target_cfg.name]
    
    # 获取射线原点（枪口位置）
    ray_origins = ray_caster.data.pos_w  # shape: [num_envs, 3]
    
    # 获取射线方向（枪口指向方向）
    ray_dirs = ray_caster.data.dir_w  # shape: [num_envs, 1, 3] → squeeze to [num_envs, 3]
    if ray_dirs.ndim == 3:
        ray_dirs = ray_dirs.squeeze(1)
    
    # 获取目标位置
    target_pos = target_asset.data.pos_w  # shape: [num_envs, 3]
    
    # 计算从射线原点到目标的向量
    to_target = target_pos - ray_origins  # shape: [num_envs, 3]
    
    # 计算到目标的距离
    dist_to_target = torch.norm(to_target, dim=-1, keepdim=True)  # shape: [num_envs, 1]
    
    # 归一化方向向量
    ray_dirs_normalized = torch.nn.functional.normalize(ray_dirs, dim=-1)  # shape: [num_envs, 3]
    to_target_normalized = torch.nn.functional.normalize(to_target + 1e-6, dim=-1)  # shape: [num_envs, 3]
    
    # 计算射线方向与目标方向的夹角余弦值（点积）
    # 值为 1 表示方向相同（完全瞄准），值为 -1 表示方向相反
    aim_error = torch.sum(ray_dirs_normalized * to_target_normalized, dim=-1, keepdim=True)  # shape: [num_envs, 1]
    
    # 转换为瞄准误差：1 - 夹角余弦值，这样 0 表示完全瞄准，2 表示方向相反
    # 再除以 2，使得范围为 [0, 1]
    aim_error = (1.0 - aim_error) / 2.0  # shape: [num_envs, 1]
    
    return aim_error


def shooting_countdown(env: ManagerBasedRLEnv) -> torch.Tensor:
    """射击倒计时观测。
    
    返回标准化的倒计时，用于帮助智能体学习定时射击。
    
    Args:
        env: 强化学习环境实例。
    
    Returns:
        倒计时张量，shape: [num_envs, 1]。范围 [-1, 1]。
    """
    # 初始化倒计时缓冲区
    if not hasattr(env, "shooting_countdown_buf"):
        env.shooting_countdown_buf = torch.ones(env.num_envs, device=env.device, dtype=torch.float32)
    
    # 初始化射击周期参数（如果环境还没有设置）
    if not hasattr(env, "shooting_period"):
        env.shooting_period = 5.0  # 射击周期：5 秒
        env.shooting_phase_reset = torch.randint(
            0, int(env.shooting_period / env.step_dt), 
            (env.num_envs,), 
            device=env.device
        ).float()
    
    # 更新倒计时
    current_step = env.episode_length_buf % int(env.shooting_period / env.step_dt)
    
    # 计算当前周期内的进度（0 到 1）
    progress = current_step.float() / (env.shooting_period / env.step_dt)
    
    # 转换为倒计时：-1（刚射过）→ +1（即将射击）
    countdown = 2.0 * progress - 1.0  # shape: [num_envs]
    
    return countdown.unsqueeze(-1)  # shape: [num_envs, 1]

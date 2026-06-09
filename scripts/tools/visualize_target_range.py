#!/usr/bin/env python3
# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Script to visualize the target range training scene."""

import argparse
import signal
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Visualize the target range training scene.")
parser.add_argument(
    "--robot",
    type=str,
    default="deeprobotics_q25",
    help="Robot model: deeprobotics_q25 / q25 (Load_sh_Link) or deeprobotics_q20a / q20a (GUN_MUZZLE)",
)
parser.add_argument("--num_steps", type=int, default=500, help="Number of simulation steps to run.")
parser.add_argument(
    "--video",
    action="store_true",
    default=False,
    help="Record video during visualization.",
)
AppLauncher.add_app_launcher_args(parser)

# Handle custom --headless argument
# Convert --headless=false or --headless=true to proper format
if "--headless=false" in sys.argv:
    sys.argv.remove("--headless=false")
elif "--headless=true" in sys.argv:
    sys.argv.remove("--headless=true")
    sys.argv.append("--headless")

args_cli, hydra_args = parser.parse_known_args()

# launch omniverse app (pass hydra_args after --headless processing)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest of the code follows."""

import torch
import numpy as np
import traceback
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.envs import ManagerBasedRLEnv


# ===== 虚拟射击系统辅助函数 =====
def quat_to_rotation_matrix(quat_xyzw):
    """
    将四元数 (x,y,z,w) 转换为3x3旋转矩阵
    
    Args:
        quat_xyzw: numpy array of shape (4,) with format [x, y, z, w]
    
    Returns:
        Rotation matrix of shape (3, 3)
    """
    qx, qy, qz, qw = quat_xyzw
    
    rot_matrix = np.array([
        [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)]
    ])
    
    return rot_matrix


def calculate_ballistics(env, step):
    """
    计算虚拟射击系统的弹道信息：枪口位置、射线方向、与目标的偏差、是否命中
    
    Args:
        env: Isaac Lab environment
        step: Current simulation step
    
    Returns:
        dict with keys: muzzle_pos, muzzle_dir, lateral_error, is_hit, hit_status_str
    """
    try:
        # 获取机器人的基座位置和方向（world frame）
        robot_pos = env.scene["robot"].data.root_pos_w.cpu().numpy()[0]
        robot_quat = env.scene["robot"].data.root_quat_w.cpu().numpy()[0]  # (x,y,z,w)
        
        # 构建旋转矩阵（从机器人本地坐标系到世界坐标系）
        rot_matrix = quat_to_rotation_matrix(robot_quat)
        
        # 计算枪口在世界坐标系中的位置
        muzzle_local = np.array(GunMuzzleCfg_for_vis.muzzle_pos_local)
        muzzle_world = robot_pos + rot_matrix @ muzzle_local
        
        # 计算射线方向（世界坐标系）
        muzzle_dir_local = np.array(GunMuzzleCfg_for_vis.muzzle_direction_local)
        muzzle_dir_world = rot_matrix @ muzzle_dir_local
        muzzle_dir_world = muzzle_dir_world / (np.linalg.norm(muzzle_dir_world) + 1e-6)
        
        # 目标位置（世界坐标系，由场景配置定义）
        target_pos = np.array([50.0, 0.0, 1.3])
        target_size = 0.5  # 50cm × 50cm 平面
        
        # 计算枪口到目标的向量
        to_target = target_pos - muzzle_world
        
        # 计算射线与目标的横向偏差（最近距离）
        # 射线参数方程: P = muzzle + t * muzzle_dir
        # 求目标点到射线的最短距离
        t = np.dot(to_target, muzzle_dir_world)
        closest_point_on_ray = muzzle_world + np.clip(t, 0, 100) * muzzle_dir_world
        lateral_error = np.linalg.norm(target_pos - closest_point_on_ray)
        
        # 判断是否命中（误差在目标大小以内）
        is_hit = lateral_error < (target_size / 2.0)
        hit_status = "✓ 命中" if is_hit else f"✗ 偏差 {lateral_error:.3f}m"
        
        return {
            "muzzle_pos": muzzle_world,
            "muzzle_dir": muzzle_dir_world,
            "lateral_error": lateral_error,
            "is_hit": is_hit,
            "hit_status_str": hit_status,
        }
        
    except Exception as e:
        return None


# 【修改3】替换环境导入：从velocity的旧靶场配置改为shooting_stability的新环境
# Import robot-specific target range configs
try:
    if args_cli.robot in ("deeprobotics_q25", "q25"):
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.shooting_stability_env_cfg import (
            Q25ShootingStabilityEnvCfg,
        )
        from robot_lab.assets.deeprobotics import Q25LoadShGunCfg

        env_cfg = Q25ShootingStabilityEnvCfg()
        GunMuzzleCfg_for_vis = Q25LoadShGunCfg
    elif args_cli.robot in ("deeprobotics_q20a", "q20a"):
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.shooting_stability_env_cfg import (
            Q20AShootingStabilityEnvCfg,
        )
        from robot_lab.assets.deeprobotics import GunMuzzleCfg

        env_cfg = Q20AShootingStabilityEnvCfg()
        GunMuzzleCfg_for_vis = GunMuzzleCfg
    else:
        print(f"[WARNING] Robot '{args_cli.robot}' target range config not found.")
        print("[INFO] Using default target range config from velocity_env_cfg.py")
        from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import TargetRangeEnvCfg
        from robot_lab.assets.deeprobotics import GunMuzzleCfg

        env_cfg = TargetRangeEnvCfg()
        GunMuzzleCfg_for_vis = GunMuzzleCfg
except ImportError as e:
    print(f"[ERROR] Failed to import config: {e}")
    print("[INFO] Falling back to default velocity target range config")
    from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import TargetRangeEnvCfg
    from robot_lab.assets.deeprobotics import GunMuzzleCfg

    env_cfg = TargetRangeEnvCfg()
    GunMuzzleCfg_for_vis = GunMuzzleCfg

# configure environment
env_cfg.scene.num_envs = 1
# disable randomization for visualization
env_cfg.observations.policy.enable_corruption = False
env_cfg.events.randomize_apply_external_force_torque = None
env_cfg.events.push_robot = None
env_cfg.curriculum.command_levels_lin_vel = None
env_cfg.curriculum.command_levels_ang_vel = None

# disable terrian curriculum
if env_cfg.scene.terrain.terrain_generator is not None:
    env_cfg.scene.terrain.curriculum = False

print("[INFO] Creating environment...")
sys.stdout.flush()
start = time.time()
env = ManagerBasedRLEnv(cfg=env_cfg)
elapsed = time.time() - start
print(f"[INFO] Environment created successfully! (took {elapsed:.2f}s)")
sys.stdout.flush()
print(f"[INFO] 场景配置:")
print(f"       环境数量: {env.num_envs}")
print(f"       环境间距: {env_cfg.scene.env_spacing}m")
print(f"       目标位置: 50m前方 (正对四足机器人)")
print(f"       目标大小: 50cm × 50cm (平面圆形)")
print(f"       目标高度: 130cm")
print(f"       射线: 绿色细线，从枪口发射，实时跟随机器人方向")
print()
print(f"[INFO] 运行可视化 {args_cli.num_steps} 步...")
print("[INFO] 可以在 Isaac Sim 查看器中与场景交互。")
print()

# 定义退出处理
exit_flag = False


def signal_handler(sig, frame):
    global exit_flag
    print("\n[INFO] 收到中断信号 (Ctrl+C)，正在关闭...")
    exit_flag = True


signal.signal(signal.SIGINT, signal_handler)

# run simulation loop
try:
    for step in range(args_cli.num_steps):
        if exit_flag:
            print("[INFO] 用户中断，退出模拟。")
            break

        try:
            # 保持机器人稳定站立
            if args_cli.robot in ("deeprobotics_q25", "q25"):
                default_joints = np.array([
                    0.0, -0.67, 1.3,  # FL hip, thigh, calf
                    0.0, -0.67, 1.3,  # FR
                    0.0, -0.67, 1.3,  # RL
                    0.0, -0.67, 1.3,  # RR
                ])
            else:
                default_joints = np.array([
                    0.0, -0.8, 1.6,    # FL_HipX, FL_HipY, FL_Knee
                    0.0, -0.8, 1.6,    # FR_HipX, FR_HipY, FR_Knee
                    0.0, -0.8, 1.6,    # HL_HipX, HL_HipY, HL_Knee
                    0.0, -0.8, 1.6,    # HR_HipX, HR_HipY, HR_Knee
                ])
            
            action = torch.from_numpy(default_joints.astype(np.float32)).to(env.device)
            action = action.unsqueeze(0).repeat(env.num_envs, 1)
            
            obs, rewards, terminated, truncated, info = env.step(action)

            # Check if environment terminated/truncated and reset if needed
            if isinstance(terminated, torch.Tensor):
                terminated = terminated.detach().cpu().numpy()
            else:
                terminated = np.asarray(terminated)
            if isinstance(truncated, torch.Tensor):
                truncated = truncated.detach().cpu().numpy()
            else:
                truncated = np.asarray(truncated)
            if np.any(terminated) or np.any(truncated):
                obs, info = env.reset()

            # 计算枪口位置和弹道信息
            if step % 50 == 0:  # 每50步打印一次
                ballistics = calculate_ballistics(env, step)
                if ballistics:
                    muzzle_pos = ballistics["muzzle_pos"]
                    muzzle_dir = ballistics["muzzle_dir"]
                    lateral_error = ballistics["lateral_error"]
                    hit_status = ballistics["hit_status_str"]
                    
                    # 显示枪口位置和射线方向
                    print(
                        f"[Step {step:4d}] 枪口位置: ({muzzle_pos[0]:7.2f}, {muzzle_pos[1]:7.2f}, {muzzle_pos[2]:6.2f}) m "
                        f"| 射线方向: ({muzzle_dir[0]:6.3f}, {muzzle_dir[1]:6.3f}, {muzzle_dir[2]:6.3f}) | {hit_status}",
                        flush=True,
                    )

            if step % 100 == 0 and step > 0:
                print(f"         运行进度: {step}/{args_cli.num_steps} ({100*step/args_cli.num_steps:.1f}%)")
                sys.stdout.flush()

        except Exception as step_error:
            print(f"[WARNING] Error at step {step}: {step_error}", flush=True)
            traceback.print_exc()
            # Continue running despite step errors
            continue

except KeyboardInterrupt:
    print("\n[INFO] 收到中断信号 (Ctrl+C)，正在关闭...")

print(f"[INFO] 完成 {args_cli.num_steps} 步的可视化!")
# Clean up
print("[INFO] 正在清理环境...")
sys.stdout.flush()
env.close()
simulation_app.close()
print("[INFO] 完成!")
sys.stdout.flush()

#!/usr/bin/env python3
# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""一条命令：先训 velocity，再训 shooting（velocity 权重部分迁移到 shooting）。

单独训练仍用原有脚本：
  velocity:  scripts/reinforcement_learning/rsl_rl/train.py --task RobotLab-Isaac-Velocity-Flat-Deeprobotics-Q25-v0 ...
  shooting:  scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py --robot q25 ...
  shooting+已有 velocity ckpt:
             train_shooting_stability.py --pretrain_from_velocity --velocity_load_run ... --velocity_checkpoint ...

Pipeline 示例：
  python scripts/reinforcement_learning/rsl_rl/train_velocity_then_shooting.py \\
    --headless --num_envs 4096

  python scripts/reinforcement_learning/rsl_rl/train_velocity_then_shooting.py \\
    --headless --skip_velocity \\
    --velocity_load_run 2026-07-10_14-30-00 --velocity_checkpoint model_10000.pt
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime

import gymnasium as gym
import torch
from isaaclab.app import AppLauncher


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Deeprobotics Q25 velocity, then shooting stability in one Isaac Sim session.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--num_envs", type=int, default=4096, help="Parallel envs for both phases.")
    parser.add_argument(
        "--velocity_task",
        type=str,
        default="RobotLab-Isaac-Velocity-Flat-Deeprobotics-Q25-v0",
        help="Isaac Lab velocity task name for phase 1.",
    )
    parser.add_argument(
        "--velocity_max_iterations",
        type=int,
        default=10_000,
        help="Phase 1 PPO iterations (ignored if --skip_velocity).",
    )
    parser.add_argument(
        "--shooting_max_iterations",
        type=int,
        default=80_000,
        help="Phase 2 PPO iterations.",
    )
    parser.add_argument(
        "--skip_velocity",
        action="store_true",
        default=False,
        help="Skip phase 1 and use an existing velocity checkpoint for shooting pretrain.",
    )
    parser.add_argument(
        "--velocity_experiment",
        type=str,
        default="deeprobotics_q25_flat",
        help="logs/rsl_rl/<name>/ for velocity runs.",
    )
    parser.add_argument(
        "--velocity_load_run",
        type=str,
        default=None,
        help="Existing velocity run folder (required with --skip_velocity).",
    )
    parser.add_argument(
        "--velocity_checkpoint",
        type=str,
        default=None,
        help="Existing velocity checkpoint (required with --skip_velocity).",
    )
    parser.add_argument(
        "--pretrain_start_stage",
        type=int,
        default=2,
        help="Shooting curriculum start stage after velocity pretrain.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        default=False,
        help="Use fast PPO preset for shooting phase only.",
    )
    parser.add_argument("--run_name", type=str, default=None, help="Optional suffix for shooting log dir.")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.skip_velocity and (args.velocity_load_run is None or args.velocity_checkpoint is None):
        raise ValueError("--skip_velocity requires --velocity_load_run and --velocity_checkpoint.")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import robot_lab.tasks  # noqa: F401
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    from robot_lab.tasks.manager_based.locomotion.shooting_stability.curriculums import (
        apply_shooting_curriculum_stage,
    )
    from robot_lab.tasks.manager_based.locomotion.shooting_stability.shooting_stability_env_cfg import (
        Q25ShootingStabilityEnvCfg,
    )
    from robot_lab.tasks.manager_based.locomotion.shooting_stability.rsl_rl_ppo_cfg import (
        DeeproboticsQ25ShootingStabilityPpoCfg,
    )
    from robot_lab.tasks.manager_based.locomotion.shooting_stability.velocity_pretrain import (
        find_latest_checkpoint,
        resolve_velocity_checkpoint,
        transfer_velocity_policy_to_shooting,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False

    velocity_ckpt_path: str | None = None
    velocity_log_dir: str | None = None

    # ------------------------------------------------------------------ Phase 1: velocity
    if not args.skip_velocity:
        print("\n" + "=" * 72, flush=True)
        print(f"[Phase 1/2] Velocity training: {args.velocity_task}", flush=True)
        print("=" * 72 + "\n", flush=True)

        vel_env_cfg = load_cfg_from_registry(args.velocity_task, "env_cfg_entry_point")
        vel_agent_cfg = load_cfg_from_registry(args.velocity_task, "rsl_rl_cfg_entry_point")
        vel_env_cfg.scene.num_envs = args.num_envs
        vel_env_cfg.seed = args.seed
        vel_env_cfg.sim.device = args.device
        vel_agent_cfg.seed = args.seed
        vel_agent_cfg.device = args.device
        vel_agent_cfg.max_iterations = args.velocity_max_iterations

        vel_log_root = os.path.abspath(os.path.join("logs", "rsl_rl", vel_agent_cfg.experiment_name))
        velocity_log_dir = os.path.join(vel_log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        vel_env_cfg.log_dir = velocity_log_dir
        os.makedirs(velocity_log_dir, exist_ok=True)
        print(f"[INFO] Velocity log dir: {velocity_log_dir}", flush=True)

        vel_env = gym.make(args.velocity_task, cfg=vel_env_cfg, render_mode=None)
        vel_env = RslRlVecEnvWrapper(vel_env, clip_actions=vel_agent_cfg.clip_actions)
        vel_runner = OnPolicyRunner(vel_env, vel_agent_cfg.to_dict(), log_dir=velocity_log_dir, device=vel_agent_cfg.device)
        vel_runner.add_git_repo_to_log(__file__)
        os.makedirs(os.path.join(velocity_log_dir, "params"), exist_ok=True)
        dump_yaml(os.path.join(velocity_log_dir, "params", "env.yaml"), vel_env_cfg)
        dump_yaml(os.path.join(velocity_log_dir, "params", "agent.yaml"), vel_agent_cfg)

        t0 = time.time()
        vel_runner.learn(num_learning_iterations=vel_agent_cfg.max_iterations, init_at_random_ep_len=True)
        print(f"[Phase 1/2] Velocity done in {time.time() - t0:.1f}s", flush=True)
        vel_env.close()

        velocity_ckpt_path = find_latest_checkpoint(velocity_log_dir)
        velocity_run_name = os.path.basename(velocity_log_dir)
        print(f"[INFO] Velocity checkpoint for pretrain: {velocity_ckpt_path}", flush=True)
    else:
        velocity_ckpt_path = resolve_velocity_checkpoint(
            args.velocity_experiment,
            args.velocity_load_run,
            args.velocity_checkpoint,
        )
        velocity_log_dir = os.path.dirname(velocity_ckpt_path)
        velocity_run_name = args.velocity_load_run
        print(f"[INFO] Skipping velocity training; using {velocity_ckpt_path}", flush=True)

    # ------------------------------------------------------------------ Phase 2: shooting
    print("\n" + "=" * 72, flush=True)
    print("[Phase 2/2] Shooting stability training (velocity pretrain)", flush=True)
    print("=" * 72 + "\n", flush=True)

    shoot_env_cfg = Q25ShootingStabilityEnvCfg()
    shoot_env_cfg.scene.num_envs = args.num_envs
    shoot_env_cfg.seed = args.seed
    shoot_env_cfg.sim.device = args.device
    shoot_env_cfg.shooting_curriculum_start_stage = int(args.pretrain_start_stage)
    shoot_env_cfg.shooting_curriculum_min_stage = max(
        shoot_env_cfg.shooting_curriculum_min_stage,
        int(args.pretrain_start_stage),
    )

    shoot_agent_cfg = DeeproboticsQ25ShootingStabilityPpoCfg()
    shoot_agent_cfg.seed = args.seed
    shoot_agent_cfg.device = args.device
    shoot_agent_cfg.max_iterations = args.shooting_max_iterations
    if args.run_name is not None:
        shoot_agent_cfg.run_name = args.run_name
    if args.fast:
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.ppo_presets import apply_fast_ppo_preset

        apply_fast_ppo_preset(shoot_agent_cfg)
        print("[INFO] --fast: shooting phase uses fast PPO preset.", flush=True)

    shoot_log_root = os.path.abspath(os.path.join("logs", "rsl_rl", shoot_agent_cfg.experiment_name))
    shoot_log_dir = os.path.join(shoot_log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    if shoot_agent_cfg.run_name:
        shoot_log_dir += f"_{shoot_agent_cfg.run_name}"
    shoot_log_dir += "_from_velocity"
    shoot_env_cfg.log_dir = shoot_log_dir
    os.makedirs(shoot_log_dir, exist_ok=True)
    print(f"[INFO] Shooting log dir: {shoot_log_dir}", flush=True)

    shoot_env = ManagerBasedRLEnv(cfg=shoot_env_cfg, render_mode=None)
    apply_shooting_curriculum_stage(shoot_env, int(args.pretrain_start_stage))
    shoot_env = RslRlVecEnvWrapper(shoot_env, clip_actions=1.0)
    shoot_runner = OnPolicyRunner(
        shoot_env, shoot_agent_cfg.to_dict(), log_dir=shoot_log_dir, device=shoot_agent_cfg.device
    )
    stats = transfer_velocity_policy_to_shooting(shoot_runner, velocity_ckpt_path, device=shoot_agent_cfg.device)
    print(f"[INFO] Velocity→shooting weight transfer: {stats}", flush=True)

    shoot_runner.add_git_repo_to_log(__file__)
    os.makedirs(os.path.join(shoot_log_dir, "params"), exist_ok=True)
    dump_yaml(os.path.join(shoot_log_dir, "params", "env.yaml"), shoot_env_cfg)
    dump_yaml(os.path.join(shoot_log_dir, "params", "agent.yaml"), shoot_agent_cfg)
    with open(os.path.join(shoot_log_dir, "params", "velocity_pretrain.txt"), "w", encoding="utf-8") as f:
        f.write(f"velocity_experiment={args.velocity_experiment}\n")
        f.write(f"velocity_load_run={velocity_run_name}\n")
        f.write(f"velocity_checkpoint={os.path.basename(velocity_ckpt_path)}\n")
        f.write(f"velocity_checkpoint_path={velocity_ckpt_path}\n")
        f.write(f"pretrain_start_stage={args.pretrain_start_stage}\n")
        for key, val in stats.items():
            f.write(f"{key}={val}\n")

    t0 = time.time()
    shoot_runner.learn(num_learning_iterations=shoot_agent_cfg.max_iterations, init_at_random_ep_len=True)
    print(f"[Phase 2/2] Shooting done in {time.time() - t0:.1f}s", flush=True)

    shoot_env.close()
    simulation_app.close()
    print("\n[INFO] Pipeline complete.", flush=True)
    print(f"  velocity logs : {velocity_log_dir}", flush=True)
    print(f"  shooting logs : {shoot_log_dir}", flush=True)


if __name__ == "__main__":
    main()

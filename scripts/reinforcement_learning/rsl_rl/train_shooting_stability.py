#!/usr/bin/env python3
# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Formal training entry point for Q20A shooting stability."""

import argparse
import os
import time
from datetime import datetime

import gymnasium as gym
import torch
from isaaclab.app import AppLauncher
from isaaclab.utils import configclass

# IsaacSim-dependent imports and RL config subclasses are delayed until after
# SimulationApp is instantiated in main().


# -----------------------------------------------------------------------------
# 命令行参数解析
# -----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Train Deeprobotics shooting stability with RSL-RL.")
    parser.add_argument(
        "--robot",
        type=str,
        default="q25",
        choices=["q20a", "q25"],
        help="Robot model: q20a (GUN_MUZZLE) or q25 (Load_sh_Link, q20b-yuan-v2_load.urdf).",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="full",
        choices=["full", "hold", "twist", "aim", "shoot"],
        help=(
            "Training project (q25 only): "
            "full=30-stage curriculum; "
            "hold=靶正对/共转 stages 1-13 (no twist); "
            "twist=靶不正对 stages 14-30 (feet planted, twist to aim); "
            "aim=瞄准 stages 1-7 (no recoil, widen then tighten); "
            "shoot=射击: easy poses recoil 2-22 N, then hard poses recoil 2-22 N."
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for environment and agent.")
    parser.add_argument(
        "--num_envs",
        type=int,
        default=4096,
        help="Number of parallel simulation environments (vectorized rollout).",
    )
    parser.add_argument("--max_iterations", type=int, default=None, help="Maximum training iterations.")
    parser.add_argument(
        "--fast",
        action="store_true",
        default=False,
        help="Faster iteration: num_steps_per_env=16, smaller network, fewer PPO epochs.",
    )
    parser.add_argument("--run_name", type=str, default=None, help="Optional run name suffix for logging.")
    parser.add_argument("--video", action="store_true", default=False, help="Record training video frames.")
    parser.add_argument("--video_length", type=int, default=200, help="Number of frames per recorded video.")
    parser.add_argument("--video_interval", type=int, default=2000, help="Record a video every N environment steps.")
    parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors for the environment.")
    parser.add_argument("--clip_actions", action="store_true", default=True, help="Clip actions before sending them to the environment.")
    parser.add_argument("--disable_clip_actions", action="store_false", dest="clip_actions", help="Disable action clipping.")
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Experiment name for logs (default: deeprobotics_q25_shooting_hit_v2 for q25).",
    )
    parser.add_argument(
        "--finetune_active_aim",
        action="store_true",
        default=False,
        help="Resume/finetune from stage 15+ checkpoint (--finetune_active_aim); default main train runs stages 1-26.",
    )
    parser.add_argument("--resume", action="store_true", default=False, help="Resume from a checkpoint.")
    parser.add_argument("--load_run", type=str, default=None, help="Run folder name to resume from.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file, e.g. model_20000.pt.")
    parser.add_argument(
        "--pretrain_from_velocity",
        action="store_true",
        default=False,
        help="Initialize shooting policy from a locomotion/velocity Q25 checkpoint (partial weight transfer).",
    )
    parser.add_argument(
        "--velocity_experiment",
        type=str,
        default="deeprobotics_q25_flat",
        help="Velocity log experiment folder under logs/rsl_rl/ (used with --pretrain_from_velocity).",
    )
    parser.add_argument(
        "--velocity_load_run",
        type=str,
        default=None,
        help="Velocity run folder name, e.g. 2026-07-10_14-30-00.",
    )
    parser.add_argument(
        "--velocity_checkpoint",
        type=str,
        default=None,
        help="Velocity checkpoint file, e.g. model_10000.pt.",
    )
    parser.add_argument(
        "--pretrain_start_stage",
        type=int,
        default=None,
        help="Shooting curriculum start stage after velocity pretrain (default 2 when --pretrain_from_velocity).",
    )
    parser.add_argument(
        "--aim_pose_bank",
        type=str,
        default=None,
        help="Pose bank recorded from a successful aim play. Required for --project shoot.",
    )
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default=None,
        help="Load policy weights only (no optimizer) from a checkpoint, e.g. an aim model before --project shoot.",
    )
    # 加入 Isaac Sim 启动参数，例如 --headless、--device、--port 等
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


# -----------------------------------------------------------------------------
# 主训练逻辑
# -----------------------------------------------------------------------------
def main():
    args = parse_args()
    # 如果录制视频，则必须打开相机输入
    if args.video:
        args.enable_cameras = True

    # 启动 Isaac Sim 应用
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    # Delay IsaacSim-dependent imports until after SimulationApp is initialized
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import (
        RslRlOnPolicyRunnerCfg,
        RslRlPpoActorCriticCfg,
        RslRlPpoAlgorithmCfg,
        RslRlVecEnvWrapper,
    )
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_tasks.utils import get_checkpoint_path
    from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
        SHOOTING_FINETUNE_MAX_ITERATIONS,
    )
    from robot_lab.tasks.manager_based.locomotion.shooting_stability.curriculums import (
        apply_shooting_curriculum_stage,
    )
    from robot_lab.tasks.manager_based.locomotion.shooting_stability.shooting_stability_env_cfg import (
        Q20AShootingStabilityEnvCfg,
        Q25ShootingStabilityEnvCfg,
        Q25ShootingStabilityFinetuneEnvCfg,
    )

    @configclass
    class Q20AShootingStabilityPpoCfg(RslRlOnPolicyRunnerCfg):
        # 每个环境采样的步数，用于 PPO 的 rollout
        num_steps_per_env = 24
        # 最大训练迭代轮数
        max_iterations = 80_000
        # 保存模型的间隔（每多少 iteration 保存一次）
        save_interval = 100
        # 实验名称，用于日志和模型目录组织
        experiment_name = "deeprobotics_q20a_shooting_stability"

        # Actor-Critic 网络结构配置
        policy = RslRlPpoActorCriticCfg(
            init_noise_std=1.0,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            activation="elu",
        )

        # PPO 算法超参数配置
        algorithm = RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        )

    # PyTorch 后端配置：允许 TF32 以提高性能，同时禁用 cudnn deterministic
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False

    if args.robot != "q25" and args.pretrain_from_velocity:
        raise ValueError("--pretrain_from_velocity is only supported for --robot q25.")
    if args.pretrain_from_velocity and args.resume:
        raise ValueError("Use either --pretrain_from_velocity or --resume, not both.")
    if args.pretrain_from_velocity and (args.velocity_load_run is None or args.velocity_checkpoint is None):
        raise ValueError("--pretrain_from_velocity requires --velocity_load_run and --velocity_checkpoint.")
    if args.project in ("hold", "twist", "aim", "shoot") and args.robot != "q25":
        raise ValueError("--project hold/twist/aim/shoot is only supported for --robot q25.")
    if args.project in ("hold", "twist", "aim", "shoot") and args.finetune_active_aim:
        raise ValueError("--project hold/twist/aim/shoot cannot be combined with --finetune_active_aim.")
    if args.init_checkpoint and (args.resume or args.pretrain_from_velocity):
        raise ValueError("--init_checkpoint cannot be combined with --resume or --pretrain_from_velocity.")
    if args.project == "shoot" and not args.aim_pose_bank:
        raise ValueError(
            "--project shoot requires --aim_pose_bank. Record one with play.py "
            "--play_record_aim_poses <path.pt> on a recovered aim checkpoint."
        )

    # 子项目（hold/twist）用课程表内置的阶段区间，不强制默认起始阶段；
    # full 项目在 --pretrain_from_velocity 时默认从阶段 2 起。
    pretrain_start_stage = args.pretrain_start_stage
    if args.pretrain_from_velocity and pretrain_start_stage is None and args.project == "full":
        pretrain_start_stage = 2

    # 创建训练任务的环境配置
    if args.robot == "q25":
        if args.project == "hold":
            from robot_lab.tasks.manager_based.locomotion.shooting_hold.shooting_hold_env_cfg import (
                Q25ShootingHoldEnvCfg,
            )

            env_cfg = Q25ShootingHoldEnvCfg()
            default_experiment = "deeprobotics_q25_shooting_hold"
        elif args.project == "twist":
            from robot_lab.tasks.manager_based.locomotion.shooting_twist.shooting_twist_env_cfg import (
                Q25ShootingTwistEnvCfg,
            )

            env_cfg = Q25ShootingTwistEnvCfg()
            default_experiment = "deeprobotics_q25_shooting_twist"
        elif args.project == "aim":
            from robot_lab.tasks.manager_based.locomotion.shooting_aim.shooting_aim_env_cfg import (
                Q25ShootingAimEnvCfg,
            )

            env_cfg = Q25ShootingAimEnvCfg()
            default_experiment = "deeprobotics_q25_shooting_aim"
        elif args.project == "shoot":
            from robot_lab.tasks.manager_based.locomotion.shooting_shoot.shooting_shoot_env_cfg import (
                Q25ShootingShootEnvCfg,
            )

            env_cfg = Q25ShootingShootEnvCfg()
            default_experiment = "deeprobotics_q25_shooting_shoot"
        elif args.finetune_active_aim:
            env_cfg = Q25ShootingStabilityFinetuneEnvCfg()
            default_experiment = "deeprobotics_q25_shooting_stability_finetune"
        else:
            env_cfg = Q25ShootingStabilityEnvCfg()
            default_experiment = "deeprobotics_q25_shooting_stability"
    else:
        env_cfg = Q20AShootingStabilityEnvCfg()
        default_experiment = "deeprobotics_q20a_shooting_stability"
    if pretrain_start_stage is not None and args.robot == "q25" and not args.finetune_active_aim:
        env_cfg.shooting_curriculum_start_stage = int(pretrain_start_stage)
        env_cfg.shooting_curriculum_min_stage = max(
            env_cfg.shooting_curriculum_min_stage,
            int(pretrain_start_stage),
        )
        print(
            f"[INFO] Shooting curriculum: start={pretrain_start_stage}, "
            f"min={env_cfg.shooting_curriculum_min_stage}",
            flush=True,
        )
    if args.project == "hold":
        print(
            f"[INFO] Q25 project=hold: 靶正对/共转, curriculum stages "
            f"{env_cfg.shooting_curriculum_start_stage}-{env_cfg.shooting_train_max_stage} (no twist).",
            flush=True,
        )
    elif args.project == "twist":
        print(
            f"[INFO] Q25 project=twist: 靶不正对, curriculum stages "
            f"{env_cfg.shooting_curriculum_start_stage}-{env_cfg.shooting_train_max_stage} "
            f"(feet planted, twist to aim).",
            flush=True,
        )
    elif args.project == "aim":
        print(
            f"[INFO] Q25 project=aim: 无后座瞄准, curriculum stages "
            f"{env_cfg.shooting_curriculum_start_stage}-{env_cfg.shooting_train_max_stage}.",
            flush=True,
        )
    elif args.project == "shoot":
        print(
            f"[INFO] Q25 project=shoot: easy poses then hard poses, curriculum stages "
            f"{env_cfg.shooting_curriculum_start_stage}-{env_cfg.shooting_train_max_stage}.",
            flush=True,
        )
    elif args.robot == "q25" and args.finetune_active_aim:
        print(
            "[INFO] Q25 finetune: resume from stage-15+ checkpoint, curriculum 15-26.",
            flush=True,
        )
    else:
        print(
            "[INFO] Q25 main train: full curriculum stages 1-26 (stage 14 twist → 15-26 twist+aim+recoil).",
            flush=True,
        )
    env_cfg.scene.num_envs = args.num_envs
    print(f"[INFO] Robot: {args.robot}, recoil link: {'Load_sh_Link' if args.robot == 'q25' else 'GUN_MUZZLE'}")
    print(f"[INFO] Training with {env_cfg.scene.num_envs} parallel environments.")
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device
    env_cfg.export_io_descriptors = args.export_io_descriptors

    # 创建 RL 训练配置
    agent_cfg = Q20AShootingStabilityPpoCfg()
    agent_cfg.experiment_name = default_experiment
    # Hold：环境裁剪 ±1 与高斯对数概率不一致时，std=1、entropy=0.01 会把动作均值漂到几十。
    if args.project in ("hold", "aim", "shoot"):
        agent_cfg.policy.init_noise_std = 0.2
        agent_cfg.algorithm.entropy_coef = 0.003
        print(
            f"[INFO] {args.project} PPO: init_noise_std=0.2, entropy_coef=0.003.",
            flush=True,
        )
    if args.finetune_active_aim and args.max_iterations is None:
        agent_cfg.max_iterations = SHOOTING_FINETUNE_MAX_ITERATIONS
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    if args.resume:
        agent_cfg.resume = True
    if args.load_run is not None:
        agent_cfg.load_run = args.load_run
    if args.checkpoint is not None:
        agent_cfg.load_checkpoint = args.checkpoint
    if args.experiment_name is not None:
        agent_cfg.experiment_name = args.experiment_name
    if args.run_name is not None:
        agent_cfg.run_name = args.run_name
    if args.seed is not None:
        agent_cfg.seed = args.seed
    agent_cfg.device = args.device
    if args.fast:
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.ppo_presets import apply_fast_ppo_preset

        apply_fast_ppo_preset(agent_cfg)
        print("[INFO] --fast enabled: num_steps_per_env=16, network [256,128,64], 3 PPO epochs.")

    # 日志目录组织：logs/rsl_rl/<experiment_name>/<timestamp>[_run_name]
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    resume_path = None
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        log_dir = os.path.dirname(resume_path)
        print(f"[INFO] Resuming from checkpoint: {resume_path}", flush=True)
    else:
        log_dir = os.path.join(log_root_path, log_dir)

    # 将日志目录写入环境配置，并创建环境实例
    env_cfg.log_dir = log_dir
    env = ManagerBasedRLEnv(cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    if args.aim_pose_bank:
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.aim_pose_bank import AimPoseBank

        env.shooting_pose_bank = AimPoseBank.load(args.aim_pose_bank)
    if args.robot == "q25" and (args.project in ("hold", "twist", "aim", "shoot") or args.finetune_active_aim):
        apply_shooting_curriculum_stage(env, env_cfg.shooting_curriculum_start_stage)
    elif pretrain_start_stage is not None and args.robot == "q25":
        apply_shooting_curriculum_stage(env, int(pretrain_start_stage))

    # 可选视频录制包装
    if args.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args.video_interval == 0,
            "video_length": args.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # 将环境包装为 RSL-RL 的向量化环境，并根据参数决定是否裁剪动作
    clip_actions_value = 1.0 if args.clip_actions else None
    env = RslRlVecEnvWrapper(env, clip_actions=clip_actions_value)

    # 创建 PPO 训练 runner
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if resume_path is not None:
        runner.load(resume_path)
        from cli_args import ensure_positive_action_std

        ensure_positive_action_std(runner)
    elif args.pretrain_from_velocity:
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.velocity_pretrain import (
            resolve_velocity_checkpoint,
            transfer_velocity_policy_to_shooting,
        )

        velocity_ckpt = resolve_velocity_checkpoint(
            args.velocity_experiment,
            args.velocity_load_run,
            args.velocity_checkpoint,
        )
        stats = transfer_velocity_policy_to_shooting(runner, velocity_ckpt, device=agent_cfg.device)
        print(f"[INFO] Velocity pretrain loaded: {stats}", flush=True)
    elif args.init_checkpoint:
        loaded = torch.load(args.init_checkpoint, map_location=agent_cfg.device, weights_only=False)
        state = loaded["model_state_dict"] if isinstance(loaded, dict) and "model_state_dict" in loaded else loaded
        runner.alg.policy.load_state_dict(state, strict=True)
        print(f"[INFO] Loaded policy weights only from: {args.init_checkpoint}", flush=True)
    if args.project in ("hold", "aim", "shoot"):
        from cli_args import ensure_positive_action_std, reset_action_std

        if args.init_checkpoint:
            reset_action_std(runner, agent_cfg.policy.init_noise_std)
        ensure_positive_action_std(runner, max_std=0.5)
    # 记录当前文件所在 git 仓库信息，便于复现
    runner.add_git_repo_to_log(__file__)

    # 保存环境和代理配置到 logs/params 下，方便后续分析和复现
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    from isaaclab.utils.io import dump_yaml

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # 开始训练，并打印耗时
    start_time = time.time()
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    print(f"Training time: {round(time.time() - start_time, 2)} seconds")

    # 训练结束后关闭环境和模拟器
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()

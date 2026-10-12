# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--keyboard", action="store_true", default=False, help="Whether to use keyboard.")
parser.add_argument(
    "--play_random_target",
    action="store_true",
    default=False,
    help="Shooting play: random target distance/azimuth each reset (default for stage 14-26: same as training).",
)
parser.add_argument(
    "--play_curriculum_stage",
    type=int,
    default=None,
    help="Shooting play: curriculum stage 1..N (default: hardest stage = max recoil).",
)
parser.add_argument(
    "--play_target_azimuth_deg",
    type=float,
    default=None,
    help="Shooting play: fix target azimuth for all envs (deg, e.g. 0=正前方). Default: per-env ±2.5°.",
)
parser.add_argument(
    "--play_straight_ahead",
    action="store_true",
    default=False,
    help="Shooting play: 靶子固定在正前方 0°、距离 100 m（等价于 --play_target_azimuth_deg 0 且不用随机靶位）。",
)
parser.add_argument(
    "--play_no_recoil",
    action="store_true",
    default=False,
    help="Shooting play: disable periodic recoil (便于只看瞄准).",
)
parser.add_argument(
    "--play_record_aim_poses",
    type=str,
    default=None,
    help="Shooting play: save aimed poses (joint pos, height, last action) for shoot training.",
)
parser.add_argument(
    "--play_log_aim_stats",
    action="store_true",
    default=False,
    help="Shooting play: print mean aim cosine / error every 200 steps.",
)
parser.add_argument(
    "--play_co_rotate",
    action="store_true",
    default=False,
    help="Shooting play: force reset co-rotate yaw to target (training only uses this in stages 2-6).",
)
parser.add_argument(
    "--play_no_co_rotate",
    action="store_true",
    default=False,
    help="Shooting play: force no co-rotate at reset (default for stage 14-26 matches training).",
)
parser.add_argument(
    "--play_ray_debug",
    action="store_true",
    default=False,
    help="Shooting play: enable muzzle RayCaster hit markers (misses spam errors; use --play_log_aim_stats instead).",
)
parser.add_argument(
    "--play_camera_follow",
    action="store_true",
    default=False,
    help="Shooting play: attach viewport to the robot each step (default off; recoil makes this look like flicker).",
)
parser.add_argument(
    "--play_telemetry_csv",
    type=str,
    default=None,
    help="Shooting play: write rl_sar-compatible shooting telemetry CSV (path). "
    "Use with --play_straight_ahead for sim2sim compare.",
)
parser.add_argument(
    "--play_telemetry_interval",
    type=float,
    default=0.5,
    help="Shooting play: telemetry CSV sample interval in seconds (default: 0.5).",
)
parser.add_argument(
    "--play_telemetry_max_time",
    type=float,
    default=None,
    help="Shooting play: stop after N seconds when telemetry CSV is enabled.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

if args_cli.task is None:
    parser.error("--task is required (use a single-line command; do not put spaces after '\\' line breaks).")

# Shell line continuation with trailing spaces after '\' leaves a lone '\\' in argv, which crashes Hydra.
_sanitized_hydra_args: list[str] = []
for _arg in hydra_args:
    if _arg in ("", "\\"):
        continue
    _sanitized_hydra_args.append(_arg)
if len(_sanitized_hydra_args) != len(hydra_args):
    print(
        "[WARNING] Ignored invalid Hydra argv tokens (often from '\\ ' line breaks). "
        "Prefer one line, e.g.: python scripts/reinforcement_learning/rsl_rl/play.py "
        f"--task {args_cli.task}",
        flush=True,
    )
hydra_args = _sanitized_hydra_args

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import math
import os
import time
import torch

from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import robot_lab.tasks  # noqa: F401  # isort: skip

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from rl_utils import camera_follow

# PLACEHOLDER: Extension template (do not remove this comment)

# Play 时若 hit_v2 尚未训练，回退到旧实验目录（避免 FileNotFoundError 导致 Isaac 直接退出）
_Q25_SHOOTING_LOG_FALLBACKS = (
    "deeprobotics_q25_shooting_stability",
    "deeprobotics_q25_shooting_hit_v2",
)


def _is_shooting_task(task_name: str) -> bool:
    """ShootingStability / ShootingHold / ShootingTwist share play telemetry and curriculum helpers."""
    return any(
        name in task_name
        for name in ("ShootingStability", "ShootingHold", "ShootingTwist", "ShootingAim", "ShootingShoot")
    )


def _resolve_rsl_rl_log_root(task_name: str, experiment_name: str) -> str:
    """解析 checkpoint 根目录；射击 Q25 在配置目录不存在时尝试已知回退名。"""
    primary = os.path.abspath(os.path.join("logs", "rsl_rl", experiment_name))
    if os.path.isdir(primary):
        return primary
    if _is_shooting_task(task_name) and "Q25" in task_name.upper():
        for fallback in _Q25_SHOOTING_LOG_FALLBACKS:
            if fallback == experiment_name:
                continue
            candidate = os.path.abspath(os.path.join("logs", "rsl_rl", fallback))
            if os.path.isdir(candidate):
                print(
                    f"[WARNING] Log dir not found: {primary}\n"
                    f"[WARNING] Using fallback experiment: {candidate}",
                    flush=True,
                )
                return candidate
    return primary


def _prepare_shooting_play_env_cfg(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg) -> None:
    """Make shooting play watchable: static camera, visible target, no 30 s reset flash."""
    num_envs = int(getattr(getattr(env_cfg, "scene", None), "num_envs", 1) or 1)
    # Keep PhysX infinite plane (same as training). A generated triangle mesh looks flat
    # but makes small feet chatter; that shows up as the whole robot wobbling.
    if hasattr(env_cfg.scene, "bullet_trajectory") and env_cfg.scene.bullet_trajectory.spawn is not None:
        env_cfg.scene.bullet_trajectory.spawn.collision_props = None
        env_cfg.scene.bullet_trajectory.spawn.rigid_props = None
    if num_envs <= 1:
        # 单机：侧后方看向靶场，近处是机器人，视线沿 +X 拉向 100 m 靶
        env_cfg.viewer.eye = (-3.5, -7.5, 2.6)
        env_cfg.viewer.lookat = (18.0, 0.0, 1.0)
        env_cfg.viewer.origin_type = "env"
        env_cfg.viewer.env_index = 0
    else:
        # 多机：拉高、拉远，世界系看整列阵型 + 100 m 绿射线打到靶
        env_cfg.scene.env_spacing = max(float(getattr(env_cfg.scene, "env_spacing", 2.5)), 4.0)
        env_cfg.viewer.origin_type = "world"
        grid = math.ceil(math.sqrt(num_envs))
        span = grid * float(env_cfg.scene.env_spacing)
        env_cfg.viewer.eye = (-8.0 - 0.2 * span, -16.0 - 0.7 * span, 6.0 + 0.3 * span)
        env_cfg.viewer.lookat = (22.0, 0.0, 1.2)
    # 30 s timeout 会整屏闪一下；演示只在摔倒时 reset
    if hasattr(env_cfg, "terminations") and hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None


def _set_viewport_far_clip(cam_prim_path: str, far_m: float = 500.0) -> None:
    """Keep the 100 m target inside the perspective camera far plane."""
    try:
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        prim = stage.GetPrimAtPath(Sdf.Path(str(cam_prim_path)))
        if not prim.IsValid():
            return
        cam = UsdGeom.Camera(prim)
        current = cam.GetClippingRangeAttr().Get()
        near_m = float(current[0]) if current is not None else 0.1
        near_m = min(near_m, 0.1)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(near_m, far_m))
        print(
            f"[INFO] Viewport far clip {cam_prim_path}: near={near_m:.2f} m far={far_m:.0f} m.",
            flush=True,
        )
    except Exception as exc:
        print(f"[WARNING] Could not extend viewport far clip: {exc}", flush=True)


def _print_available_runs(log_root_path: str) -> None:
    if not os.path.isdir(log_root_path):
        logs_rsl = os.path.abspath(os.path.join("logs", "rsl_rl"))
        if os.path.isdir(logs_rsl):
            exps = sorted(d.name for d in os.scandir(logs_rsl) if d.is_dir())
            print(f"[ERROR] Missing experiment directory: {log_root_path}")
            print("[INFO] Available experiments under logs/rsl_rl/:")
            for name in exps:
                print(f"       {name}")
            print(
                "[INFO] Train first, e.g.: python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py "
                "--robot q25 --headless --run_name hit_v2",
                flush=True,
            )
        return
    available = sorted(d.name for d in os.scandir(log_root_path) if d.is_dir() and not d.name.startswith("."))
    if available:
        print("[INFO] Available runs under this experiment:")
        for name in available:
            print(f"       {name}")
        print('[INFO] Example: --load_run "2026-06-02_23-56-55"')


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    is_shooting = _is_shooting_task(task_name)
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    elif is_shooting:
        # GUI + 100 m beams: 64 often dies in scene clone / Nucleus plane load.
        env_cfg.scene.num_envs = 16
    else:
        env_cfg.scene.num_envs = 64
    if is_shooting:
        _prepare_shooting_play_env_cfg(env_cfg)
        print(
            f"[INFO] Shooting play: {env_cfg.scene.num_envs} robots "
            "(override with --num_envs N; 16/32 is the stable GUI range).",
            flush=True,
        )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # spawn the robot randomly in the grid (instead of their terrain levels)
    env_cfg.scene.terrain.max_init_terrain_level = None
    # reduce the number of terrains to save memory (do not shrink the shooting play mesh plane)
    if (not is_shooting) and env_cfg.scene.terrain.terrain_generator is not None:
        env_cfg.scene.terrain.terrain_generator.num_rows = 5
        env_cfg.scene.terrain.terrain_generator.num_cols = 5
        env_cfg.scene.terrain.terrain_generator.curriculum = False

    # disable randomization for play
    env_cfg.observations.policy.enable_corruption = False
    # remove random pushing (velocity/locomotion tasks only)
    if hasattr(env_cfg.events, "randomize_apply_external_force_torque"):
        env_cfg.events.randomize_apply_external_force_torque = None
    if hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None
    # 射击任务 play：关闭自动课程，固定 CLI/默认阶段（hold=13，twist/full=最高阶段）
    if _is_shooting_task(task_name):
        env_cfg.curriculum = None
        if hasattr(env_cfg.events, "randomize_rigid_body_material"):
            env_cfg.events.randomize_rigid_body_material = None
        control_dt = env_cfg.decimation * env_cfg.sim.dt
        if hasattr(env_cfg.scene, "muzzle_ray_caster"):
            # 训练时 performance 把射线更新关掉(1e9)；play 必须恢复，否则射线永远打不中靶
            env_cfg.scene.muzzle_ray_caster.update_period = control_dt
            if args_cli.play_ray_debug:
                env_cfg.scene.muzzle_ray_caster.debug_vis = True

    # disable velocity curriculum
    if env_cfg.curriculum is not None:
        if hasattr(env_cfg.curriculum, "command_levels_lin_vel"):
            env_cfg.curriculum.command_levels_lin_vel = None
        if hasattr(env_cfg.curriculum, "command_levels_ang_vel"):
            env_cfg.curriculum.command_levels_ang_vel = None

    if args_cli.keyboard:
        env_cfg.scene.num_envs = 1
        env_cfg.terminations.time_out = None
        env_cfg.commands.base_velocity.debug_vis = False
        config = Se2KeyboardCfg(
            v_x_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_x[1],
            v_y_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_y[1],
            omega_z_sensitivity=env_cfg.commands.base_velocity.ranges.ang_vel_z[1],
        )
        controller = Se2Keyboard(config)
        env_cfg.observations.policy.velocity_commands = ObsTerm(
            func=lambda env: torch.tensor(controller.advance(), dtype=torch.float32).unsqueeze(0).to(env.device),
        )

    # specify directory for logging experiments
    log_root_path = _resolve_rsl_rl_log_root(task_name, agent_cfg.experiment_name)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        try:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        except (ValueError, FileNotFoundError) as exc:
            print(f"[ERROR] {exc}")
            _print_available_runs(log_root_path)
            return

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if _is_shooting_task(task_name):
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
            PLAY_DEFAULT_CURRICULUM_STAGE,
            PLAY_TRAINING_MATCH_STAGE_MIN,
            SHOOTING_AIM_MAX_STAGE,
            SHOOTING_CURRICULUM_NUM_STAGES,
            SHOOTING_HOLD_MAX_STAGE,
            SHOOTING_SHOOT_MAX_STAGE,
            TARGET_AZIMUTH_RANGE_RAD,
            TARGET_DISTANCE_M,
            TARGET_DISTANCE_RANGE_M,
        )
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.curriculums import (
            apply_shooting_curriculum_stage,
        )

        play_stage = args_cli.play_curriculum_stage
        if play_stage is None:
            if "ShootingAim" in task_name:
                play_stage = SHOOTING_AIM_MAX_STAGE
            elif "ShootingShoot" in task_name or "ShootingHold" in task_name:
                play_stage = SHOOTING_SHOOT_MAX_STAGE if "ShootingShoot" in task_name else SHOOTING_HOLD_MAX_STAGE
            else:
                play_stage = PLAY_DEFAULT_CURRICULUM_STAGE
        play_stage = int(max(1, min(play_stage, SHOOTING_CURRICULUM_NUM_STAGES)))
        apply_shooting_curriculum_stage(env.unwrapped, play_stage)

        # 共转：默认沿用课程配置；仅 CLI 显式覆盖
        if args_cli.play_co_rotate:
            env.unwrapped.shooting_co_rotate_root_yaw = True
            env.unwrapped.shooting_preshape_hip_twist = False
        elif args_cli.play_no_co_rotate:
            az_lo, az_hi = env.unwrapped.shooting_target_azimuth_range
            env.unwrapped.shooting_co_rotate_root_yaw = False
            env.unwrapped.shooting_preshape_hip_twist = (az_hi - az_lo) > 1e-6

        if hasattr(env.unwrapped, "shooting_play_azimuth_buf"):
            del env.unwrapped.shooting_play_azimuth_buf

        if args_cli.play_no_recoil:
            env.unwrapped.shooting_recoil_enabled = False
            env.unwrapped.shooting_recoil_force_range = (0.0, 0.0)

        if args_cli.play_straight_ahead and args_cli.play_target_azimuth_deg is None:
            args_cli.play_target_azimuth_deg = 0.0

        play_fixed_target = args_cli.play_straight_ahead or (
            args_cli.play_target_azimuth_deg is not None and not args_cli.play_random_target
        )

        training_match_reset = (not play_fixed_target) and (
            args_cli.play_random_target or play_stage >= PLAY_TRAINING_MATCH_STAGE_MIN
        )
        has_azimuth_offset = play_stage >= 2

        if play_fixed_target:
            env.unwrapped.shooting_target_distance_range = (TARGET_DISTANCE_M, TARGET_DISTANCE_M)
            az = math.radians(args_cli.play_target_azimuth_deg)
            env.unwrapped.shooting_target_azimuth_range = (az, az)
            env.unwrapped.shooting_play_per_env_azimuth = True
            if not env.unwrapped.shooting_co_rotate_root_yaw:
                env.unwrapped.shooting_preshape_hip_twist = abs(az) > 1e-6
            env.unwrapped.shooting_play_azimuth_buf = torch.full(
                (env.unwrapped.num_envs,),
                az,
                device=env.unwrapped.device,
            )
            recoil_lo, recoil_hi = env.unwrapped.shooting_recoil_force_range
            recoil_note = (
                "no recoil"
                if args_cli.play_no_recoil
                else f"recoil {recoil_lo:.0f}~{recoil_hi:.0f} N @ 80 ms"
            )
            co_note = "co-rotate" if env.unwrapped.shooting_co_rotate_root_yaw else "active aim (no co-rotate)"
            print(
                f"[INFO] Shooting play: stage {play_stage} fixed demo | "
                f"distance {TARGET_DISTANCE_M:.0f} m | "
                f"azimuth {args_cli.play_target_azimuth_deg:.1f}° | {co_note} | {recoil_note}.",
                flush=True,
            )
        elif training_match_reset:
            env.unwrapped.shooting_target_distance_range = TARGET_DISTANCE_RANGE_M
            env.unwrapped.shooting_play_per_env_azimuth = False
            if args_cli.play_target_azimuth_deg is not None:
                az = math.radians(args_cli.play_target_azimuth_deg)
                env.unwrapped.shooting_target_azimuth_range = (az, az)
            elif has_azimuth_offset:
                env.unwrapped.shooting_target_azimuth_range = TARGET_AZIMUTH_RANGE_RAD
            if not env.unwrapped.shooting_co_rotate_root_yaw:
                az_lo, az_hi = env.unwrapped.shooting_target_azimuth_range
                env.unwrapped.shooting_preshape_hip_twist = (az_hi - az_lo) > 1e-6
            recoil_lo, recoil_hi = env.unwrapped.shooting_recoil_force_range
            recoil_note = (
                "no recoil"
                if args_cli.play_no_recoil
                else f"recoil {recoil_lo:.0f}~{recoil_hi:.0f} N @ 80 ms"
            )
            co_note = "co-rotate" if env.unwrapped.shooting_co_rotate_root_yaw else "active aim (no co-rotate)"
            print(
                f"[INFO] Shooting play: stage {play_stage} training-matched | "
                f"distance {TARGET_DISTANCE_RANGE_M[0]:.0f}~{TARGET_DISTANCE_RANGE_M[1]:.0f} m | "
                f"azimuth ±2.5° per reset | {co_note} | {recoil_note}.",
                flush=True,
            )
        elif not args_cli.play_random_target:
            env.unwrapped.shooting_target_distance_range = (
                TARGET_DISTANCE_RANGE_M[0],
                TARGET_DISTANCE_RANGE_M[0],
            )
            if args_cli.play_target_azimuth_deg is not None:
                az = math.radians(args_cli.play_target_azimuth_deg)
                env.unwrapped.shooting_target_azimuth_range = (az, az)
                env.unwrapped.shooting_play_per_env_azimuth = True
                if not env.unwrapped.shooting_co_rotate_root_yaw:
                    env.unwrapped.shooting_preshape_hip_twist = True
                env.unwrapped.shooting_play_azimuth_buf = torch.full(
                    (env.unwrapped.num_envs,),
                    az,
                    device=env.unwrapped.device,
                )
                mode_desc = (
                    f"target azimuth={args_cli.play_target_azimuth_deg:.1f}°"
                    f"{' (root co-rotate)' if env.unwrapped.shooting_co_rotate_root_yaw else ' (yaw=0, hip twist)'}"
                )
            elif has_azimuth_offset:
                env.unwrapped.shooting_target_azimuth_range = TARGET_AZIMUTH_RANGE_RAD
                env.unwrapped.shooting_play_per_env_azimuth = True
                if not env.unwrapped.shooting_co_rotate_root_yaw:
                    env.unwrapped.shooting_preshape_hip_twist = True
                mode_desc = (
                    "target ±2.5° fixed per env"
                    + (" (root co-rotate)" if env.unwrapped.shooting_co_rotate_root_yaw else " (yaw=0, hip twist)")
                )
            elif play_stage == 1:
                env.unwrapped.shooting_target_azimuth_range = (0.0, 0.0)
                env.unwrapped.shooting_play_per_env_azimuth = False
                mode_desc = "stage 1 stand only, target straight ahead"
            else:
                env.unwrapped.shooting_target_azimuth_range = (0.0, 0.0)
                env.unwrapped.shooting_play_per_env_azimuth = False
                mode_desc = "azimuth 0°"
            recoil_note = " | no recoil" if args_cli.play_no_recoil else ""
            print(
                f"[INFO] Shooting play: stage {play_stage}, distance={TARGET_DISTANCE_RANGE_M[0]:.0f} m, "
                f"{mode_desc}{recoil_note}.",
                flush=True,
            )
        else:
            env.unwrapped.shooting_target_distance_range = TARGET_DISTANCE_RANGE_M
            env.unwrapped.shooting_play_per_env_azimuth = False
            if has_azimuth_offset:
                env.unwrapped.shooting_target_azimuth_range = TARGET_AZIMUTH_RANGE_RAD
            if not env.unwrapped.shooting_co_rotate_root_yaw:
                az_lo, az_hi = env.unwrapped.shooting_target_azimuth_range
                env.unwrapped.shooting_preshape_hip_twist = (az_hi - az_lo) > 1e-6
            print(
                f"[INFO] Shooting play: random target each reset (stage {play_stage}, training-like).",
                flush=True,
            )

        # gym.make() 内部已 reset 一次，但早于上方 play 靶位/方位设置；必须再 reset 才能把靶子摆到正确位置。
        env.unwrapped.reset()
        _set_viewport_far_clip(getattr(env_cfg.viewer, "cam_prim_path", "/OmniverseKit_Persp"))
        print("[INFO] Shooting play: applied env reset with play target/azimuth settings.", flush=True)
        print(
            "[INFO] Shooting play viewport: static camera (no recoil follow), "
            f"{env.unwrapped.num_envs} envs, 100 m muzzle beam to target, no 30 s timeout.",
            flush=True,
        )

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    # 射击训练脚本把动作裁到 ±1.0；agent yaml 默认 clip_actions=None，play 不裁会把关节打飞
    clip_actions = agent_cfg.clip_actions
    if is_shooting and clip_actions is None:
        clip_actions = 1.0
    env = RslRlVecEnvWrapper(env, clip_actions=clip_actions)
    if is_shooting:
        print(f"[INFO] Shooting play clip_actions={clip_actions}.", flush=True)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    pose_recorder = None
    if args_cli.play_record_aim_poses:
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.aim_pose_bank import AimPoseRecorder

        pose_recorder = AimPoseRecorder(args_cli.play_record_aim_poses)
        print(
            f"[INFO] Recording aimed poses to {args_cli.play_record_aim_poses} "
            "(lateral miss < 0.25 m for 0.3 s, feet not moving).",
            flush=True,
        )

    log_aim = args_cli.play_log_aim_stats and _is_shooting_task(task_name)
    if log_aim:
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.utils import math as math_utils
        from robot_lab.tasks.manager_based.locomotion.shooting_stability import mdp as shooting_mdp

        from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
            TARGET_HIT_RADIUS_M,
        )

        def _pct(t, q):
            return torch.quantile(t, q).item()

        def _muzzle_yaw_err_deg():
            """枪口水平指向与靶心方位的 yaw 误差（度），区分"瞄不准"(均值大) vs "瞄了但抖"(均值小、p90 大)。"""
            origins, ray_dirs_n, _ = shooting_mdp._aim_muzzle_pose(
                env.unwrapped, SceneEntityCfg("target"), aim_body_name="Load_sh_Link"
            )
            to_target = env.unwrapped.scene["target"].data.root_pos_w - origins
            muzzle_yaw = torch.atan2(ray_dirs_n[:, 1], ray_dirs_n[:, 0])
            target_yaw = torch.atan2(to_target[:, 1], to_target[:, 0])
            return torch.rad2deg(torch.abs(math_utils.wrap_to_pi(target_yaw - muzzle_yaw)))

        def _muzzle_pitch_err_deg():
            """枪口俯仰与靶心仰角之差（度）。yaw 很小但 miss 很大时通常是 pitch。"""
            origins, ray_dirs_n, _ = shooting_mdp._aim_muzzle_pose(
                env.unwrapped, SceneEntityCfg("target"), aim_body_name="Load_sh_Link"
            )
            to_target = env.unwrapped.scene["target"].data.root_pos_w - origins
            muzzle_el = torch.atan2(ray_dirs_n[:, 2], torch.linalg.norm(ray_dirs_n[:, :2], dim=-1))
            target_el = torch.atan2(to_target[:, 2], torch.linalg.norm(to_target[:, :2], dim=-1))
            return torch.rad2deg(target_el - muzzle_el)

        def _scalar_std(t: torch.Tensor) -> float:
            return 0.0 if t.numel() <= 1 else t.std().item()

        def _mean_aim_stats():
            miss_m = shooting_mdp._aim_lateral_miss_m(
                env.unwrapped,
                SceneEntityCfg("target"),
                aim_body_name="Load_sh_Link",
            )
            on_target = (miss_m < TARGET_HIT_RADIUS_M).float().mean().item()
            ray_hit = shooting_mdp._muzzle_ray_hit_mask(env.unwrapped).float().mean().item()
            aim_cos = shooting_mdp._aim_cosine_alignment(
                env.unwrapped,
                SceneEntityCfg("target"),
                aim_body_name="Load_sh_Link",
            )
            yaw_err = _muzzle_yaw_err_deg()
            pitch_err = _muzzle_pitch_err_deg()
            height = env.unwrapped.scene["robot"].data.root_pos_w[:, 2]
            az = getattr(env.unwrapped, "shooting_play_azimuth_buf", None)
            az_str = ""
            if az is not None:
                az_str = f", target_az_deg={torch.rad2deg(az).abs().mean().item():.2f}"
            return (
                f"[AimStats] lateral_miss_m: mean={miss_m.mean().item():.3f} "
                f"p50={_pct(miss_m, 0.5):.3f} p90={_pct(miss_m, 0.9):.3f} (hit if <{TARGET_HIT_RADIUS_M}), "
                f"on_target={on_target * 100:.1f}%, ray_hit={ray_hit * 100:.1f}%\n"
                f"           muzzle_yaw_err_deg: mean={yaw_err.mean().item():.3f} "
                f"p50={_pct(yaw_err, 0.5):.3f} p90={_pct(yaw_err, 0.9):.3f} std={_scalar_std(yaw_err):.3f} "
                f"(hit needs <~0.14 deg @100 m), cos={aim_cos.mean().item():.4f}{az_str}\n"
                f"           muzzle_pitch_err_deg: mean={pitch_err.mean().item():.3f} "
                f"p50={_pct(pitch_err, 0.5):.3f} p90={_pct(pitch_err, 0.9):.3f}, "
                f"root_z={height.mean().item():.3f} m"
            )

    # reset environment (get_observations() does not run reset events)
    obs, _ = env.reset()
    timestep = 0
    telemetry_writer = None
    if args_cli.play_telemetry_csv and _is_shooting_task(task_name):
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.play_telemetry import (
            ShootingTelemetryWriter,
        )

        telemetry_path = args_cli.play_telemetry_csv
        telemetry_writer = ShootingTelemetryWriter(
            telemetry_path,
            interval_s=args_cli.play_telemetry_interval,
            aim_body_name="Load_sh_Link" if "Q25" in task_name.upper() else "GUN_MUZZLE",
        )
        telemetry_writer.maybe_write(env.unwrapped, t_s=0.0)
        print(
            f"[INFO] Shooting play telemetry enabled for task={task_name}, "
            f"max_time={args_cli.play_telemetry_max_time}",
            flush=True,
        )

    # simulate environment
    try:
        while simulation_app.is_running():
            start_time = time.time()
            # run everything in inference mode
            with torch.inference_mode():
                # agent stepping
                actions = policy(obs)
                # actions = torch.zeros_like(actions)
                # env stepping
                obs, _, dones, _ = env.step(actions)
                # reset recurrent states for episodes that have terminated
                policy_nn.reset(dones)
                if pose_recorder is not None:
                    pose_recorder.update(env.unwrapped, actions, dones)
                if log_aim and timestep % 200 == 0:
                    print(_mean_aim_stats(), flush=True)
                if telemetry_writer is not None:
                    telemetry_writer.maybe_write(env.unwrapped, t_s=(timestep + 1) * dt)
            timestep += 1
            if pose_recorder is not None and timestep % 200 == 0:
                pose_recorder.save()
                print(f"[INFO] Aimed poses recorded so far: {pose_recorder.count}", flush=True)
            if args_cli.video and timestep >= args_cli.video_length:
                break
            if (
                telemetry_writer is not None
                and args_cli.play_telemetry_max_time is not None
                and (timestep * dt) >= args_cli.play_telemetry_max_time
            ):
                print(
                    f"[INFO] Reached --play_telemetry_max_time={args_cli.play_telemetry_max_time}s, stopping.",
                    flush=True,
                )
                break

            if args_cli.keyboard or (is_shooting and args_cli.play_camera_follow):
                camera_follow(env)

            # time delay for real-time evaluation
            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        if pose_recorder is not None:
            pose_recorder.save()

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()

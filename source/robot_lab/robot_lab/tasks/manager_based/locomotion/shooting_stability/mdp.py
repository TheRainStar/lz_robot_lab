# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
射击稳定性 MDP。

任务目标（训练重点）：
  1. 重置时机体 + 枪口射线正对靶心；
  2. 周期性后座力冲击时，尽量保持指向靶心（姿态稳定）；
  3. 四足贴地、足端不滑，避免原地打转。
"""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

from robot_lab.assets.deeprobotics import Q25LoadShGunCfg
from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import (
    AIM_LATERAL_MISS_L2_CAP_M,
    AIM_LATERAL_MISS_STD_M,
    PLANTED_TWIST_HIP_GAIN,
    RECOIL_AIM_RETENTION_S,
    RECOIL_INTERVAL_S,
    RESET_STAND_HEIGHT_Q25,
    TARGET_AZIMUTH_RANGE_RAD,
    TARGET_BOARD_SIZE_M,
    TARGET_DISTANCE_RANGE_M,
    TARGET_HEIGHT_M,
    TARGET_HIT_RADIUS_M,
)
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import *


def _get_aim_body_ids(robot: Articulation, aim_body_name: str) -> int:
    body_ids, _ = robot.find_bodies(aim_body_name)
    if len(body_ids) == 0:
        body_ids, _ = robot.find_bodies("Load_sh_Link")
    if len(body_ids) == 0:
        body_ids, _ = robot.find_bodies("GUN_MUZZLE")
    return body_ids[0]


def _aim_muzzle_pose(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
    aim_forward_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
    muzzle_pos_local: tuple[float, float, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """枪口世界坐标、指向单位向量、到靶距离。"""
    robot: Articulation = env.scene["robot"]
    target_asset = env.scene[target_cfg.name]
    body_id = _get_aim_body_ids(robot, aim_body_name)

    if muzzle_pos_local is None:
        muzzle_pos_local = Q25LoadShGunCfg.muzzle_pos_local
    body_pos = robot.data.body_pos_w[:, body_id]
    quat_w = robot.data.body_quat_w[:, body_id]
    muzzle_offset = torch.tensor(muzzle_pos_local, device=env.device, dtype=torch.float32)
    origins = body_pos + math_utils.quat_apply(quat_w, muzzle_offset.unsqueeze(0).expand(env.num_envs, -1))

    axis = torch.tensor(aim_forward_axis, device=env.device, dtype=torch.float32)
    axis = axis / (torch.linalg.norm(axis) + 1e-6)
    ray_dirs_n = torch.nn.functional.normalize(
        math_utils.quat_apply(quat_w, axis.unsqueeze(0).expand(env.num_envs, -1)),
        dim=-1,
    )
    to_target = target_asset.data.root_pos_w - origins
    dist = torch.linalg.norm(to_target + 1e-6, dim=-1)
    return origins, ray_dirs_n, dist


def _aim_cosine_alignment(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
    aim_forward_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """枪口 +X 与靶心方向夹角余弦（仅作诊断；命中判定请用 _aim_lateral_miss_m）。"""
    del sensor_cfg
    origins, ray_dirs_n, _ = _aim_muzzle_pose(env, target_cfg, aim_body_name, aim_forward_axis)
    target_asset = env.scene[target_cfg.name]
    to_target_n = torch.nn.functional.normalize(target_asset.data.root_pos_w - origins + 1e-6, dim=-1)
    return torch.sum(ray_dirs_n * to_target_n, dim=-1)


def _aim_lateral_miss_m(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
    aim_forward_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> torch.Tensor:
    """枪口射线在靶距处的横向脱靶量（米）。<TARGET_HIT_RADIUS_M 才算穿过靶板宽向（500 mm）。"""
    origins, ray_dirs_n, dist = _aim_muzzle_pose(env, target_cfg, aim_body_name, aim_forward_axis)
    target_asset = env.scene[target_cfg.name]
    to_target_n = torch.nn.functional.normalize(target_asset.data.root_pos_w - origins + 1e-6, dim=-1)
    sin_theta = torch.linalg.norm(torch.cross(ray_dirs_n, to_target_n, dim=-1), dim=-1)
    return dist * sin_theta


def _muzzle_ray_hit_mask(
    env: ManagerBasedRLEnv,
    sensor_name: str = "muzzle_ray_caster",
) -> torch.Tensor:
    """RayCaster 是否击中靶 mesh（play 须将 update_period 设为控制步，勿用训练用的 1e9）。"""
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    hits = env.scene.sensors[sensor_name].data.ray_hits_w[:, 0, :]
    return ~torch.any(torch.isinf(hits), dim=-1)


def _ensure_recoil_aim_timer(env: ManagerBasedRLEnv) -> torch.Tensor:
    if not hasattr(env, "recoil_aim_timer"):
        env.recoil_aim_timer = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    return env.recoil_aim_timer


def _recoil_window_active(env: ManagerBasedRLEnv) -> torch.Tensor:
    """连发保持窗：每次冲击后 RECOIL_AIM_RETENTION_S 内为真；窗长 2× 射速故连射期几乎不断档。"""
    timer = _ensure_recoil_aim_timer(env)
    step = getattr(env, "common_step_counter", 0)
    if not hasattr(env, "_recoil_timer_last_step"):
        env._recoil_timer_last_step = -1
    if step != env._recoil_timer_last_step:
        env._recoil_timer_last_step = step
        env.recoil_aim_timer = torch.clamp(timer - 1, min=0)
        timer = env.recoil_aim_timer
    return timer > 0


##
# 观测
##
def muzzle_aim_error(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """瞄准误差观测：0=命中区内，1=脱靶 >= 2×靶半径。"""
    del sensor_cfg
    miss_m = _aim_lateral_miss_m(env, target_cfg, aim_body_name=aim_body_name)
    aim_error = (miss_m / (2.0 * TARGET_HIT_RADIUS_M)).clamp(0.0, 1.0)
    return aim_error.unsqueeze(-1)


def shooting_countdown(env: ManagerBasedRLEnv) -> torch.Tensor:
    """射击相位提示（与 80 ms 后座力射速同周期，辅助策略感知连发节奏）。"""
    step = getattr(env, "common_step_counter", 0)
    cycle = max(int(RECOIL_INTERVAL_S[0] / env.step_dt), 1)
    phase = float(step % cycle) / float(cycle)
    return torch.full((env.num_envs, 1), 2.0 * phase - 1.0, device=env.device, dtype=torch.float32)


def _apply_hip_differential_twist(
    robot: Articulation,
    env_ids: torch.Tensor,
    target_azimuths: torch.Tensor,
    hip_gain: float = PLANTED_TWIST_HIP_GAIN,
) -> torch.Tensor:
    """髋关节差动预扭身：不改 root yaw，仅调整四足髋部以近似机身偏航（Load_sh 与 base 固连）。"""
    joint_pos = robot.data.default_joint_pos[env_ids].clone()
    for joint_idx, joint_name in enumerate(robot.joint_names):
        if "_hip_joint" not in joint_name:
            continue
        side_sign = 1.0 if joint_name.startswith(("FL_", "RL_")) else -1.0
        joint_pos[:, joint_idx] = joint_pos[:, joint_idx] + hip_gain * target_azimuths * side_sign
    return joint_pos


def shooting_joint_pos_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """关节偏离惩罚：相对 reset 后瞄准参考姿态，而非 URDF 默认角（允许扭身）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    ref_joint_pos = getattr(env, "shooting_aim_default_joint_pos", asset.data.default_joint_pos)
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    running_reward = torch.linalg.norm(
        (asset.data.joint_pos[:, asset_cfg.joint_ids] - ref_joint_pos[:, asset_cfg.joint_ids]), dim=1
    )
    reward = torch.where(
        torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
        running_reward,
        stand_still_scale * running_reward,
    )
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


##
# 重置：机体站立，足端贴地；阶段 7 靶心方位偏置，需扭身瞄准（Load_sh_Link 与 base_link 固连）
##
def reset_shooting_ready_state(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
    target_distance_range: tuple[float, float] | None = None,
    target_height: float = TARGET_HEIGHT_M,
    yaw_range: tuple[float, float] = (0.0, 0.0),
    target_azimuth_range: tuple[float, float] | None = None,
    stand_height: float = RESET_STAND_HEIGHT_Q25,
):
    """重置为射击预备姿态：四足站立；靶距与方位角可在配置范围内随机。"""
    robot: Articulation = env.scene[asset_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]

    if len(env_ids) == 0:
        return

    if target_azimuth_range is None:
        resolved_target_azimuth_range: tuple[float, float] = getattr(
            env, "shooting_target_azimuth_range", TARGET_AZIMUTH_RANGE_RAD
        )
    else:
        resolved_target_azimuth_range = target_azimuth_range
    if target_distance_range is None:
        resolved_target_distance_range: tuple[float, float] = getattr(
            env, "shooting_target_distance_range", TARGET_DISTANCE_RANGE_M
        )
    else:
        resolved_target_distance_range = target_distance_range
    if hasattr(env, "shooting_robot_yaw_range"):
        yaw_range = env.shooting_robot_yaw_range

    root_states = robot.data.default_root_state[env_ids].clone()
    body_yaws = math_utils.sample_uniform(yaw_range[0], yaw_range[1], (len(env_ids),), device=env.device)
    if getattr(env, "shooting_play_per_env_azimuth", False):
        # Play：每个 env 在首次 reset 采样一次方位偏角，之后保持不变（可看见偏靶且不会闪烁）
        if not hasattr(env, "shooting_play_azimuth_buf"):
            az_lo, az_hi = resolved_target_azimuth_range
            env.shooting_play_azimuth_buf = math_utils.sample_uniform(
                az_lo, az_hi, (env.num_envs,), device=env.device
            )
        target_azimuths = env.shooting_play_azimuth_buf[env_ids]
    elif resolved_target_azimuth_range[0] == resolved_target_azimuth_range[1]:
        target_azimuths = torch.full((len(env_ids),), resolved_target_azimuth_range[0], device=env.device)
    else:
        target_azimuths = math_utils.sample_uniform(
            resolved_target_azimuth_range[0], resolved_target_azimuth_range[1], (len(env_ids),), device=env.device
        )
    target_distances = math_utils.sample_uniform(
        resolved_target_distance_range[0], resolved_target_distance_range[1], (len(env_ids),), device=env.device
    )
    target_world_yaws = body_yaws + target_azimuths
    if getattr(env, "shooting_co_rotate_root_yaw", False):
        # 共转阶段：靶仍随机落在世界方位 target_world_yaws，但机身 yaw 同步对准靶。
        # 之前用 body_yaw -= target_azimuth 会让枪口和靶保留 ±target_azimuth 的相对误差。
        body_yaws = target_world_yaws
    relative_target_azimuths = math_utils.wrap_to_pi(target_world_yaws - body_yaws)

    yaw_quats = math_utils.quat_from_euler_xyz(
        torch.zeros_like(body_yaws),
        torch.zeros_like(body_yaws),
        body_yaws,
    )
    root_orientations = math_utils.quat_mul(root_states[:, 3:7], yaw_quats)
    root_positions = root_states[:, 0:3] + env.scene.env_origins[env_ids]
    root_positions[:, 2] = stand_height

    pose_joint_pos = None
    pose_last_action = None
    pose_bin = getattr(env, "shooting_pose_bin", "") or ""
    pose_bank = getattr(env, "shooting_pose_bank", None)
    if pose_bank is not None and pose_bin:
        pose_joint_pos, pose_height, pose_last_action = pose_bank.sample(pose_bin, len(env_ids), env.device)
        root_positions[:, 2] = pose_height

    robot.write_root_pose_to_sim(torch.cat([root_positions, root_orientations], dim=-1), env_ids=env_ids)
    robot.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)

    if pose_joint_pos is not None:
        joint_pos = pose_joint_pos
    else:
        joint_pos = robot.data.default_joint_pos[env_ids].clone()
        if getattr(env, "shooting_preshape_hip_twist", False) and torch.any(relative_target_azimuths.abs() > 1e-6):
            joint_pos = _apply_hip_differential_twist(robot, env_ids, relative_target_azimuths)
    if not hasattr(env, "shooting_aim_default_joint_pos"):
        env.shooting_aim_default_joint_pos = robot.data.default_joint_pos.clone()
    env.shooting_aim_default_joint_pos[env_ids] = joint_pos
    robot.write_joint_state_to_sim(
        joint_pos,
        torch.zeros_like(joint_pos),
        env_ids=env_ids,
    )

    # 靶心：水平距机器人 target_distances，高度为距地面 target_height（国标半身靶 1.4 m）。
    aim_angles = target_world_yaws
    forward = torch.stack(
        [
            torch.cos(aim_angles) * target_distances,
            torch.sin(aim_angles) * target_distances,
            torch.zeros_like(aim_angles),
        ],
        dim=-1,
    )
    target_positions = root_positions + forward
    target_positions[:, 2] = target_height
    target_states = target.data.default_root_state[env_ids].clone()
    target.write_root_pose_to_sim(
        torch.cat([target_positions, target_states[:, 3:7]], dim=-1),
        env_ids=env_ids,
    )

    if not hasattr(env, "shooting_home_xy"):
        env.shooting_home_xy = torch.zeros(env.num_envs, 2, device=env.device)
    env.shooting_home_xy[env_ids] = root_positions[:, :2]
    if not hasattr(env, "shooting_target_azimuth_buf"):
        env.shooting_target_azimuth_buf = torch.zeros(env.num_envs, device=env.device)
    env.shooting_target_azimuth_buf[env_ids] = relative_target_azimuths

    if not hasattr(env, "shooting_hold_yaw_buf"):
        env.shooting_hold_yaw_buf = torch.zeros(env.num_envs, device=env.device)
    _, _, reset_yaw = math_utils.euler_xyz_from_quat(root_orientations)
    env.shooting_hold_yaw_buf[env_ids] = reset_yaw

    if pose_last_action is not None:
        if not hasattr(env, "shooting_reset_last_action"):
            env.shooting_reset_last_action = torch.zeros(
                env.num_envs, pose_last_action.shape[-1], device=env.device
            )
            env.shooting_pending_last_action_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.shooting_reset_last_action[env_ids] = pose_last_action
        env.shooting_pending_last_action_mask[env_ids] = True

    # 清除后座力保持窗口
    _ensure_recoil_aim_timer(env)
    env.recoil_aim_timer[env_ids] = 0
    if hasattr(env, "shooting_flag"):
        env.shooting_flag[env_ids] = False

    # 课程阶段 1 默认无后座力；立即应用阶段 1
    if not hasattr(env, "shooting_recoil_enabled"):
        from robot_lab.tasks.manager_based.locomotion.shooting_stability.curriculums import (
            apply_shooting_curriculum_stage,
        )

        apply_shooting_curriculum_stage(env, 1)


##
# 奖励：四足贴地
##
def feet_planted_static(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_force_threshold: float = 1.0,
    foot_vel_std: float = 0.05,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    in_contact = forces_z > contact_force_threshold

    asset: Articulation = env.scene[asset_cfg.name]
    foot_speed = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :], dim=-1)
    slip = torch.sum(foot_speed * in_contact.float(), dim=-1)

    all_feet_contact = torch.all(in_contact, dim=-1).float()
    upright = torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0.0, 1.0)
    return all_feet_contact * torch.exp(-slip / foot_vel_std) * upright


def feet_slide_static_stance(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_force_threshold: float = 1.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > contact_force_threshold

    asset: Articulation = env.scene[asset_cfg.name]
    footvel_rel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w.unsqueeze(1)
    foot_lateral_speed = torch.linalg.norm(footvel_rel[..., :2], dim=-1)
    slip = torch.sum(foot_lateral_speed * in_contact.float(), dim=-1)
    upright = torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0.0, 1.0)
    return slip * upright


def root_yaw_hold_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚相对 reset 时机身 yaw 漂移（共转对准后须保持朝向，否则横向脱靶迅速变大）。"""
    if not hasattr(env, "shooting_hold_yaw_buf"):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
    yaw_err = math_utils.wrap_to_pi(yaw - env.shooting_hold_yaw_buf)
    upright = torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 1.0)
    return yaw_err * yaw_err * upright


def base_xy_drift_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚机身在水平面相对 reset 原点的位移（足端锚定、只扭身瞄准）。"""
    if not hasattr(env, "shooting_home_xy"):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    drift = robot.data.root_pos_w[:, :2] - env.shooting_home_xy
    upright = torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 1.0)
    return torch.linalg.norm(drift, dim=-1) * upright


def body_twist_planted(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    aim_body_name: str = "Load_sh_Link",
    yaw_std: float = 0.10,
    foot_vel_std: float = 0.03,
    base_vel_std: float = 0.08,
) -> torch.Tensor:
    """足端贴地、机身近乎静止时，奖励枪口水平朝向对准靶心（本地 yaw 误差，不依赖 100 m 脱靶）。"""
    planted = feet_planted_static(
        env, sensor_cfg, asset_cfg, contact_force_threshold=1.0, foot_vel_std=foot_vel_std
    )
    robot: Articulation = env.scene[asset_cfg.name]
    base_xy_speed = torch.linalg.norm(robot.data.root_lin_vel_b[:, :2], dim=-1)
    still = torch.exp(-base_xy_speed / base_vel_std)
    origins, ray_dirs_n, _ = _aim_muzzle_pose(env, target_cfg, aim_body_name=aim_body_name)
    target_asset = env.scene[target_cfg.name]
    to_target = target_asset.data.root_pos_w - origins
    muzzle_yaw = torch.atan2(ray_dirs_n[:, 1], ray_dirs_n[:, 0])
    target_yaw = torch.atan2(to_target[:, 1], to_target[:, 0])
    yaw_err = torch.abs(math_utils.wrap_to_pi(target_yaw - muzzle_yaw))
    align = torch.exp(-yaw_err / yaw_std)
    upright = torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 1.0)
    return planted * still * align * upright


def body_twist_motion_planted(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    aim_body_name: str = "Load_sh_Link",
    yaw_rate_std: float = 0.12,
    yaw_rate_cap: float = 0.8,
    foot_vel_std: float = 0.03,
    base_vel_std: float = 0.08,
) -> torch.Tensor:
    """足端贴地、机身近乎静止时，奖励方位角（yaw）扭身运动；不要求对准靶。"""
    planted = feet_planted_static(
        env, sensor_cfg, asset_cfg, contact_force_threshold=1.0, foot_vel_std=foot_vel_std
    )
    robot: Articulation = env.scene[asset_cfg.name]
    base_xy_speed = torch.linalg.norm(robot.data.root_lin_vel_b[:, :2], dim=-1)
    still = torch.exp(-base_xy_speed / base_vel_std)
    upright = torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 1.0)

    body_id = _get_aim_body_ids(robot, aim_body_name)
    yaw_rate = torch.abs(robot.data.body_ang_vel_w[:, body_id, 2])
    motion = 1.0 - torch.exp(-yaw_rate / max(yaw_rate_std, 1e-6))
    if yaw_rate_cap > 1e-6:
        motion = motion * torch.exp(-torch.clamp(yaw_rate - yaw_rate_cap, min=0.0) / yaw_rate_cap)
    return planted * still * motion * upright


def body_twist_aim_planted(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    aim_body_name: str = "Load_sh_Link",
    aim_std: float = 0.12,
    foot_vel_std: float = 0.03,
    base_vel_std: float = 0.08,
) -> torch.Tensor:
    """足端贴地且机身几乎不移动时，奖励扭身对准靶心。"""
    aim = aim_alignment_exp(env, target_cfg, aim_body_name=aim_body_name, std=aim_std)
    planted = feet_planted_static(
        env, sensor_cfg, asset_cfg, contact_force_threshold=1.0, foot_vel_std=foot_vel_std
    )
    robot: Articulation = env.scene[asset_cfg.name]
    base_xy_speed = torch.linalg.norm(robot.data.root_lin_vel_b[:, :2], dim=-1)
    still = torch.exp(-base_xy_speed / base_vel_std)
    return aim * planted * still


def target_azimuth_obs(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """靶心相对机体 +X 的方位角观测（sin, cos），阶段 7 中 Load_sh_Link 需扭身对准。"""
    if not hasattr(env, "shooting_target_azimuth_buf"):
        return torch.zeros(env.num_envs, 2, device=env.device)
    az = env.shooting_target_azimuth_buf
    return torch.stack([torch.sin(az), torch.cos(az)], dim=-1)


##
# 奖励：瞄准与后座力下保持指向（训练核心）
##
def aim_alignment_exp(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
    std: float = AIM_LATERAL_MISS_STD_M,
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """全程奖励：100 m 处横向脱靶量（米）越小越高；std 为米（默认 0.12）。"""
    del sensor_cfg
    miss_m = _aim_lateral_miss_m(env, target_cfg, aim_body_name=aim_body_name)
    return torch.exp(-miss_m / std)


def muzzle_ray_hit(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("muzzle_ray_caster"),
) -> torch.Tensor:
    """射线命中靶 mesh（1/0）。训练时 RayCaster 可能被禁用，此时恒为 0。"""
    return _muzzle_ray_hit_mask(env, sensor_cfg.name).float()


def _ballistic_board_gap_m(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
) -> tuple[torch.Tensor, torch.Tensor]:
    """枪口 +X 射线与靶板面的交点。命中时 gap=0；脱靶时 gap 是交点到靶板矩形的距离（米）。"""
    origins, ray_dirs_n, _ = _aim_muzzle_pose(env, target_cfg, aim_body_name=aim_body_name)
    target_asset = env.scene[target_cfg.name]
    center = target_asset.data.root_pos_w
    quat = target_asset.data.root_quat_w
    half = origins.new_tensor(TARGET_BOARD_SIZE_M) * 0.5
    local_axis = torch.zeros_like(ray_dirs_n)
    local_axis[:, 0] = 1.0
    normal = math_utils.quat_apply(quat, local_axis)
    denom = torch.sum(ray_dirs_n * normal, dim=-1)
    safe = denom.abs() > 1e-4
    t = torch.sum((center - origins) * normal, dim=-1) / denom.clamp(min=-1e6, max=1e6)
    forward = safe & (t > 0.05)
    impact = origins + t.unsqueeze(-1) * ray_dirs_n
    local = math_utils.quat_apply_inverse(quat, impact - center)
    outside = (local.abs() - half).clamp(min=0.0)
    gap = torch.linalg.norm(outside[:, 1:], dim=-1)
    on_board = forward & (outside[:, 1] <= 1e-6) & (outside[:, 2] <= 1e-6)
    gap = torch.where(on_board, torch.zeros_like(gap), torch.where(forward, gap, torch.full_like(gap, 5.0)))
    return on_board, gap


def ballistic_board_hit(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
) -> torch.Tensor:
    """模拟弹道的枪口射线打在靶板上为 1，否则为 0。"""
    hit, _ = _ballistic_board_gap_m(env, target_cfg, aim_body_name=aim_body_name)
    return hit.float()


def ballistic_aim_exp(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
    std: float = 0.75,
) -> torch.Tensor:
    """射线交点离靶板越近越高；打中靶板时为 1。std 用米，给脱靶时留回靶的梯度。"""
    _, gap_m = _ballistic_board_gap_m(env, target_cfg, aim_body_name=aim_body_name)
    return torch.exp(-gap_m / max(std, 1e-6))


def on_target_hit(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
    hit_radius_m: float = TARGET_HIT_RADIUS_M,
) -> torch.Tensor:
    """100 m 处横向脱靶 < hit_radius（默认 0.25 m）即视为穿过 500 mm 宽靶板。"""
    miss_m = _aim_lateral_miss_m(env, target_cfg, aim_body_name=aim_body_name)
    return (miss_m < hit_radius_m).float()


def aim_lateral_miss_l2(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
    max_miss_m: float = AIM_LATERAL_MISS_L2_CAP_M,
) -> torch.Tensor:
    """横向脱靶量平方（米²），封顶避免摔倒时 reward 爆炸。"""
    miss_m = _aim_lateral_miss_m(env, target_cfg, aim_body_name=aim_body_name)
    miss_m = torch.clamp(miss_m, max=max_miss_m)
    return miss_m * miss_m


def recoil_aim_retention(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
    aim_std: float = 0.08,
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """后座力冲击后的短时间窗内，额外奖励保持对准靶心。"""
    active = _recoil_window_active(env)
    aim = aim_alignment_exp(env, target_cfg, aim_body_name=aim_body_name, std=aim_std, sensor_cfg=sensor_cfg)
    return aim * active.float()


def recoil_posture_stability(
    env: ManagerBasedRLEnv,
    ang_vel_std: float = 0.25,
    attitude_std: float = 0.15,
) -> torch.Tensor:
    """后座力窗口内：惩罚机身角速度 + 倾斜，鼓励抗冲击姿态稳定。"""
    active = _recoil_window_active(env)
    robot: Articulation = env.scene["robot"]
    ang_vel = torch.linalg.norm(robot.data.root_ang_vel_b, dim=-1)
    tilt = torch.linalg.norm(robot.data.projected_gravity_b[:, :2], dim=-1)
    stability = torch.exp(-ang_vel / ang_vel_std) * torch.exp(-tilt / attitude_std)
    return stability * active.float()


def muzzle_aim_accuracy(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg,
    aim_body_name: str = "Load_sh_Link",
    std: float = 0.12,
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """枪口朝向与靶心的对准奖励（角对准，非 100m 直线距离）。"""
    del sensor_cfg
    return aim_alignment_exp(env, target_cfg, aim_body_name=aim_body_name, std=std)


def muzzle_stability_at_shooting(
    env: ManagerBasedRLEnv,
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
    aim_body_name: str = "Load_sh_Link",
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """射击瞬间：对准靶心 + 低角速度（兼容旧 shooting_flag 逻辑）。"""
    if not hasattr(env, "shooting_flag"):
        env.shooting_flag = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    is_shooting = env.shooting_flag
    if is_shooting.ndim > 1:
        is_shooting = is_shooting.squeeze(-1)

    aim = aim_alignment_exp(env, target_cfg, aim_body_name=aim_body_name, std=0.1, sensor_cfg=sensor_cfg)
    robot: Articulation = env.scene["robot"]
    ang_penalty = torch.linalg.norm(robot.data.root_ang_vel_b, dim=-1).clamp(0.0, 0.5)
    reward = torch.where(is_shooting, aim * torch.exp(-ang_penalty / 0.08), torch.zeros_like(aim))
    env.shooting_flag[is_shooting] = False
    return reward


def recoil_attitude_stability(env: ManagerBasedRLEnv, std: float = 0.2) -> torch.Tensor:
    """全程机身直立稳定（辅助）。"""
    robot: Articulation = env.scene["robot"]
    tilt = torch.linalg.norm(robot.data.projected_gravity_b[:, :2], dim=-1)
    return torch.exp(-tilt / std)


##
# 事件：后座力
##
def _resolve_recoil_body_ids(robot: Articulation, gun_cfg) -> list[int]:
    body_name = getattr(gun_cfg, "recoil_body_name", "Load_sh_Link")
    body_ids, _ = robot.find_bodies(body_name)
    if len(body_ids) == 0:
        body_ids, _ = robot.find_bodies("base_link")
    if len(body_ids) == 0:
        body_ids = [0]
    return body_ids


def apply_periodic_recoil_force(
    env: ManagerBasedRLEnv,
    env_ids,
    gun_cfg,
    force_range: tuple = (40.0, 45.0),
):
    """在 Load_sh_Link / GUN_MUZZLE 上施加固定方向后座力，并开启瞄准保持奖励窗口。"""
    if not getattr(env, "shooting_recoil_enabled", False):
        return

    force_range = getattr(env, "shooting_recoil_force_range", force_range)
    force_low = min(abs(force_range[0]), abs(force_range[1]))
    force_high = max(abs(force_range[0]), abs(force_range[1]))
    if force_high <= 0.0:
        return

    robot: Articulation = env.scene["robot"]
    if not hasattr(env, "shooting_flag"):
        env.shooting_flag = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    if abs(force_high - force_low) <= 1e-6:
        recoil_magnitude = torch.full((len(env_ids), 1), force_high, device=env.device)
    else:
        recoil_magnitude = torch.empty(len(env_ids), 1, device=env.device).uniform_(force_low, force_high)
    force_vec = torch.zeros(len(env_ids), 6, device=env.device)
    # 枪口朝 +X，后座力固定沿 -X；课程只配置正数幅值，不再用正负号表示方向。
    force_vec[:, 0] = -recoil_magnitude.squeeze()
    force_vec[:, 2] = recoil_magnitude.squeeze() * 0.167

    body_ids = _resolve_recoil_body_ids(robot, gun_cfg)
    robot.set_external_force_and_torque(
        forces=force_vec[:, :3].unsqueeze(1),
        torques=force_vec[:, 3:].unsqueeze(1),
        body_ids=body_ids,
        env_ids=env_ids,
    )

    retention_steps = max(int(RECOIL_AIM_RETENTION_S / env.step_dt), 1)
    timer = _ensure_recoil_aim_timer(env)
    timer[env_ids] = torch.maximum(timer[env_ids], torch.tensor(retention_steps, device=env.device))
    env.shooting_flag[env_ids] = True


def apply_stability_probe(
    env: ManagerBasedRLEnv,
    env_ids,
    body_name: str = "base_link",
):
    """机身水平面内的小随机力，每 0.2 s 一次。只在瞄准课程里打开，用来排除站不稳的瞄准姿态。"""
    if not getattr(env, "shooting_probe_enabled", False):
        return
    force_range = getattr(env, "shooting_probe_force_range", (0.0, 0.0))
    force_low = min(abs(force_range[0]), abs(force_range[1]))
    force_high = max(abs(force_range[0]), abs(force_range[1]))
    if force_high <= 0.0:
        return

    robot: Articulation = env.scene["robot"]
    if abs(force_high - force_low) <= 1e-6:
        magnitude = torch.full((len(env_ids),), force_high, device=env.device)
    else:
        magnitude = torch.empty(len(env_ids), device=env.device).uniform_(force_low, force_high)
    heading = torch.empty(len(env_ids), device=env.device).uniform_(0.0, 2.0 * torch.pi)
    force = torch.zeros(len(env_ids), 1, 3, device=env.device)
    force[:, 0, 0] = magnitude * torch.cos(heading)
    force[:, 0, 1] = magnitude * torch.sin(heading)
    torque = torch.zeros_like(force)
    body_ids, _ = robot.find_bodies(body_name)
    if len(body_ids) == 0:
        body_ids = [0]
    robot.set_external_force_and_torque(
        forces=force,
        torques=torque,
        body_ids=body_ids,
        env_ids=env_ids,
    )


def last_action(env: ManagerBasedRLEnv) -> torch.Tensor:
    """上一拍动作。射击复位会在动作管理器清零之后，把瞄准结束时的动作写回来。"""
    mask = getattr(env, "shooting_pending_last_action_mask", None)
    stored = getattr(env, "shooting_reset_last_action", None)
    if mask is not None and stored is not None and bool(mask.any()):
        env.action_manager._action[mask] = stored[mask]
        env.action_manager._prev_action[mask] = stored[mask]
        joint_term = env.action_manager.get_term("joint_pos")
        joint_term._raw_actions[mask] = stored[mask]
        mask[:] = False
    return env.action_manager.action

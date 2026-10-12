# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0
"""Write shooting telemetry CSV compatible with rl_sar MuJoCo logger."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import torch
from isaaclab.managers import SceneEntityCfg

from robot_lab.tasks.manager_based.locomotion.shooting_stability import mdp as shooting_mdp
from robot_lab.tasks.manager_based.locomotion.shooting_stability.constants import TARGET_HIT_RADIUS_M

# Must match Isaac Lab Q25 runtime robot.joint_names / action order.
Q25_JOINT_NAMES = [
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
]


def _header(joint_names: list[str]) -> list[str]:
    cols = [
        "t",
        "roll_deg",
        "pitch_deg",
        "yaw_deg",
        "gyro_x",
        "gyro_y",
        "gyro_z",
        "base_x",
        "base_y",
        "base_z",
        "target_x",
        "target_y",
        "target_z",
        "impact_x",
        "impact_y",
        "impact_z",
        "delta_x",
        "delta_y",
        "delta_z",
        "lateral_miss_m",
        "vertical_miss_m",
        "aim_error",
        "hit",
        "aim_on",
        "recoil_on",
    ]
    for name in joint_names:
        cols.extend([f"q_{name}", f"tau_est_{name}", f"tau_cmd_{name}"])
    return cols


def _quat_wxyz_to_rpy_deg(quat_wxyz: torch.Tensor) -> tuple[float, float, float]:
    """Isaac root quat is (w, x, y, z)."""
    w, x, y, z = [float(v) for v in quat_wxyz.tolist()]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    rad2deg = 180.0 / math.pi
    return roll * rad2deg, pitch * rad2deg, yaw * rad2deg


def _ray_plane_impact(
    muzzle_pos: torch.Tensor,
    ray_dir: torch.Tensor,
    target_pos: torch.Tensor,
    azimuth: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect muzzle ray with target plane; return impact and delta=impact-target (env0)."""
    nx = -math.cos(azimuth)
    ny = -math.sin(azimuth)
    nz = 0.0
    plane_n = torch.tensor([nx, ny, nz], device=muzzle_pos.device, dtype=muzzle_pos.dtype)
    plane_offset = torch.dot(plane_n, target_pos)
    denom = torch.dot(plane_n, ray_dir)
    impact = target_pos.clone()
    if abs(float(denom)) > 1e-6:
        t = (plane_offset - torch.dot(plane_n, muzzle_pos)) / denom
        if float(t) > 0.0:
            impact = muzzle_pos + t * ray_dir
    delta = impact - target_pos
    return impact, delta


class ShootingTelemetryWriter:
    """Append-compatible CSV writer for env index 0."""

    def __init__(
        self,
        path: str | Path,
        *,
        env_index: int = 0,
        interval_s: float = 0.5,
        aim_body_name: str = "Load_sh_Link",
        joint_names: list[str] | None = None,
    ):
        self.path = Path(path)
        self.env_index = env_index
        self.interval_s = max(float(interval_s), 1e-3)
        self.aim_body_name = aim_body_name
        self.joint_names = list(joint_names or Q25_JOINT_NAMES)
        self._next_t = 0.0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(_header(self.joint_names))
        print(f"[INFO] Shooting telemetry CSV: {self.path}", flush=True)

    def maybe_write(self, env, t_s: float) -> None:
        if t_s + 1e-9 < self._next_t:
            return
        self._next_t = t_s + self.interval_s
        self._write_once(env, t_s)

    def _write_once(self, env, t_s: float) -> None:
        robot = env.scene["robot"]
        target = env.scene["target"]
        i = self.env_index

        root_quat = robot.data.root_quat_w[i]
        roll, pitch, yaw = _quat_wxyz_to_rpy_deg(root_quat)
        gyro = robot.data.root_ang_vel_b[i]
        base_pos = robot.data.root_pos_w[i]

        target_cfg = SceneEntityCfg("target")
        origins, ray_dirs_n, _ = shooting_mdp._aim_muzzle_pose(
            env, target_cfg, aim_body_name=self.aim_body_name
        )
        target_pos = target.data.root_pos_w[i]
        az_buf = getattr(env, "shooting_target_azimuth_buf", None)
        if az_buf is not None:
            azimuth = float(az_buf[i].item())
        else:
            to_t = target_pos - origins[i]
            azimuth = float(torch.atan2(to_t[1], to_t[0]).item())

        impact, delta = _ray_plane_impact(origins[i], ray_dirs_n[i], target_pos, azimuth)
        # lateral in target plane: rotate world delta by -azimuth
        lateral = abs(float(delta[1] * math.cos(azimuth) - delta[0] * math.sin(azimuth)))
        vertical = abs(float(delta[2]))
        # also keep angular-miss style for aim_error compatibility with training obs scale
        miss_m = shooting_mdp._aim_lateral_miss_m(env, target_cfg, aim_body_name=self.aim_body_name)[i]
        aim_error = float(torch.clamp(miss_m / (2.0 * TARGET_HIT_RADIUS_M), 0.0, 1.0).item())
        hit = 1 if lateral < TARGET_HIT_RADIUS_M else 0
        recoil_on = 1 if getattr(env, "shooting_recoil_enabled", False) else 0

        # joint order mapping
        name_to_idx = {n: k for k, n in enumerate(robot.joint_names)}
        q = robot.data.joint_pos[i]
        # applied torque is the closest analog to tau_est / tau_cmd in Isaac
        if hasattr(robot.data, "applied_torque"):
            tau = robot.data.applied_torque[i]
        else:
            tau = torch.zeros_like(q)

        row = [
            f"{t_s:.6f}",
            f"{roll:.6f}",
            f"{pitch:.6f}",
            f"{yaw:.6f}",
            f"{float(gyro[0]):.6f}",
            f"{float(gyro[1]):.6f}",
            f"{float(gyro[2]):.6f}",
            f"{float(base_pos[0]):.6f}",
            f"{float(base_pos[1]):.6f}",
            f"{float(base_pos[2]):.6f}",
            f"{float(target_pos[0]):.6f}",
            f"{float(target_pos[1]):.6f}",
            f"{float(target_pos[2]):.6f}",
            f"{float(impact[0]):.6f}",
            f"{float(impact[1]):.6f}",
            f"{float(impact[2]):.6f}",
            f"{float(delta[0]):.6f}",
            f"{float(delta[1]):.6f}",
            f"{float(delta[2]):.6f}",
            f"{lateral:.6f}",
            f"{vertical:.6f}",
            f"{aim_error:.6f}",
            str(hit),
            "1",
            str(recoil_on),
        ]
        for name in self.joint_names:
            j = name_to_idx.get(name)
            if j is None:
                row.extend(["nan", "nan", "nan"])
            else:
                qi = float(q[j])
                ti = float(tau[j])
                row.extend([f"{qi:.6f}", f"{ti:.6f}", f"{ti:.6f}"])

        with self.path.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(row)

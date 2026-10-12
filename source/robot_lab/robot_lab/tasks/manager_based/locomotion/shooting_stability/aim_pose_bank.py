# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""瞄准成功姿态库：射击训练的初始姿态从这里抽样。

难度用左右髋不对称加上一拍动作的平均幅度。中位数及以下为 easy，其余为 hard。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

HIT_RADIUS_M = 0.25
HOLD_S = 0.3
MAX_ROOT_SPEED_M_S = 0.2
MIN_ROOT_HEIGHT_M = 0.40


def pose_difficulty(joint_pos: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
    """越大越难站。髋顺序为 FL, FR, RL, RR。"""
    hip = joint_pos[:, :4]
    asymmetry = (hip[:, 0] - hip[:, 1]).abs() + (hip[:, 2] - hip[:, 3]).abs()
    action_mag = last_action.abs().mean(dim=-1)
    return asymmetry + 0.5 * action_mag


@dataclass
class AimPoseBank:
    joint_pos: torch.Tensor
    root_height: torch.Tensor
    last_action: torch.Tensor
    difficulty: torch.Tensor
    easy_index: torch.Tensor
    hard_index: torch.Tensor
    median_difficulty: float

    @classmethod
    def from_samples(
        cls,
        joint_pos: torch.Tensor,
        root_height: torch.Tensor,
        last_action: torch.Tensor,
    ) -> AimPoseBank:
        if joint_pos.ndim != 2 or joint_pos.shape[0] < 2:
            raise ValueError(f"Aim pose bank needs at least 2 samples, got {tuple(joint_pos.shape)}.")
        if last_action.shape != joint_pos.shape:
            raise ValueError(
                f"last_action shape {tuple(last_action.shape)} != joint_pos shape {tuple(joint_pos.shape)}."
            )
        difficulty = pose_difficulty(joint_pos, last_action)
        median = float(difficulty.median().item())
        easy = (difficulty <= median).nonzero(as_tuple=False).flatten()
        hard = (difficulty > median).nonzero(as_tuple=False).flatten()
        if hard.numel() == 0:
            hard = easy
        if easy.numel() == 0:
            easy = hard
        return cls(
            joint_pos=joint_pos.float().cpu(),
            root_height=root_height.float().cpu().reshape(-1),
            last_action=last_action.float().cpu().clamp(-1.0, 1.0),
            difficulty=difficulty.float().cpu(),
            easy_index=easy.cpu(),
            hard_index=hard.cpu(),
            median_difficulty=median,
        )

    def summary(self) -> str:
        return (
            f"poses={self.joint_pos.shape[0]} easy={self.easy_index.numel()} "
            f"hard={self.hard_index.numel()} median_difficulty={self.median_difficulty:.4f}"
        )

    def sample(self, pose_bin: str, count: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        index = self.easy_index if pose_bin == "easy" else self.hard_index
        if pose_bin not in ("easy", "hard"):
            raise ValueError(f"Unknown pose bin {pose_bin!r}.")
        choice = index[torch.randint(0, index.numel(), (count,))]
        return (
            self.joint_pos[choice].to(device),
            self.root_height[choice].to(device),
            self.last_action[choice].to(device),
        )

    def save(self, path: str) -> None:
        torch.save(
            {
                "joint_pos": self.joint_pos,
                "root_height": self.root_height,
                "last_action": self.last_action,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> AimPoseBank:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        bank = cls.from_samples(payload["joint_pos"], payload["root_height"], payload["last_action"])
        print(f"[INFO] Aim pose bank: {path} ({bank.summary()})", flush=True)
        return bank


class AimPoseRecorder:
    """Play 时收集已经对准约 0.3 s 的姿态。"""

    def __init__(self, path: str, max_samples: int = 8192):
        self.path = path
        self.max_samples = max_samples
        self._streak: torch.Tensor | None = None
        self._joint_pos: list[torch.Tensor] = []
        self._height: list[torch.Tensor] = []
        self._action: list[torch.Tensor] = []

    @property
    def count(self) -> int:
        return sum(t.shape[0] for t in self._joint_pos)

    def update(self, env, actions: torch.Tensor, dones: torch.Tensor) -> None:
        from isaaclab.managers import SceneEntityCfg

        from robot_lab.tasks.manager_based.locomotion.shooting_stability import mdp as shooting_mdp

        if self.count >= self.max_samples:
            return
        if self._streak is None or self._streak.shape[0] != env.num_envs:
            self._streak = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        done_mask = dones.reshape(-1).to(device=env.device) > 0
        self._streak[done_mask] = 0

        need = max(1, int(round(HOLD_S / env.step_dt)))
        miss = shooting_mdp._aim_lateral_miss_m(env, SceneEntityCfg("target"), aim_body_name="Load_sh_Link")
        robot = env.scene["robot"]
        speed = torch.linalg.norm(robot.data.root_lin_vel_w, dim=-1)
        height = robot.data.root_pos_w[:, 2]
        good = (miss < HIT_RADIUS_M) & (speed < MAX_ROOT_SPEED_M_S) & (height > MIN_ROOT_HEIGHT_M)
        self._streak = torch.where(good, self._streak + 1, torch.zeros_like(self._streak))
        ready = (self._streak == need).nonzero(as_tuple=False).flatten()
        if ready.numel() == 0:
            return
        room = self.max_samples - self.count
        if ready.numel() > room:
            ready = ready[:room]
        self._joint_pos.append(robot.data.joint_pos[ready].detach().cpu())
        self._height.append(height[ready].detach().cpu())
        self._action.append(actions[ready].detach().float().cpu().clamp(-1.0, 1.0))
        self._streak[ready] = 0

    def save(self) -> int:
        if self.count == 0:
            print(f"[WARNING] No aimed poses recorded, not writing {self.path}.", flush=True)
            return 0
        joint_pos = torch.cat(self._joint_pos, dim=0)
        root_height = torch.cat(self._height, dim=0)
        last_action = torch.cat(self._action, dim=0)
        torch.save(
            {"joint_pos": joint_pos, "root_height": root_height, "last_action": last_action},
            self.path,
        )
        bank = AimPoseBank.from_samples(joint_pos, root_height, last_action)
        print(f"[INFO] Wrote aim pose bank {self.path} ({bank.summary()})", flush=True)
        return self.count

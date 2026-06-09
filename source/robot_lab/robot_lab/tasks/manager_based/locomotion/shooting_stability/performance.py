# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""训练运行时性能优化（不改变任务语义时可安全启用）。"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg


def apply_training_runtime_optimizations(env_cfg: ManagerBasedRLEnvCfg) -> None:
    """降低每轮 rollout 的仿真开销。

    - 接触力传感器按控制步更新（而非每个物理子步）
    - 禁用枪口射线网格投射（训练奖励用 mdp._aim_lateral_miss_m；play 须恢复 update_period）
    """
    control_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.scene.contact_forces.update_period = control_dt
    if hasattr(env_cfg.scene, "muzzle_ray_caster"):
        env_cfg.scene.muzzle_ray_caster.update_period = 1.0e9

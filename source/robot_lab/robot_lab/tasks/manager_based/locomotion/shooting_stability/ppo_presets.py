# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""PPO 训练速度预设（缩短每轮 wall-clock，略减每轮样本量）。"""

from __future__ import annotations

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg


def apply_fast_ppo_preset(agent_cfg: RslRlOnPolicyRunnerCfg) -> None:
    """更快迭代：更少 rollout 步、更小网络、更少 PPO epoch。"""
    agent_cfg.num_steps_per_env = 16
    agent_cfg.policy.actor_hidden_dims = [256, 128, 64]
    agent_cfg.policy.critic_hidden_dims = [256, 128, 64]
    agent_cfg.algorithm.num_learning_epochs = 3
    agent_cfg.algorithm.num_mini_batches = 2

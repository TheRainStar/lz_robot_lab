#!/usr/bin/env bash
# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0
#
# 项目1「靶正对」四足射击：机身正对/共转，无需扭身，后座力 0→22 N 递增（课程阶段 1–13）。
# 从零训练（不带 velocity 迁移）。默认 4096 并行环境；额外参数直接透传，
# 覆盖示例（argparse 取最后一个值）： bash train_shooting_hold.sh --num_envs 2048
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "${SCRIPT_DIR}/train.py" \
  --task=RobotLab-Isaac-ShootingHold-Deeprobotics-Q25-v0 \
  --headless \
  --num_envs 4096 \
  "$@"

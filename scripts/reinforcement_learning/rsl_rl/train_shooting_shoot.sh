#!/usr/bin/env bash
# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0
#
# 射击：阶段 3–13，复位已对准，后座力 2→22 N。默认 4096 环境。
# 从瞄准权重热启动：bash train_shooting_shoot.sh --init_checkpoint <aim>/model_<N>.pt
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "${SCRIPT_DIR}/train_shooting_stability.py" \
  --headless --robot q25 --num_envs 4096 --project shoot \
  "$@"

#!/usr/bin/env bash
# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0
#
# 瞄准：阶段 1–2，后座力为 0。默认 4096 环境。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "${SCRIPT_DIR}/train_shooting_stability.py" \
  --headless --robot q25 --num_envs 4096 --project aim \
  "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export EXPO_SFT_CHECKPOINT="${EXPO_SFT_CHECKPOINT:-$PWD/.deploy/checkpoints/pi05_single_RTC}"
export EXPO_DATASET="${EXPO_DATASET:-/mnt/data/users/zhaohuan/workspace/data/cap_lerobot_v2.1}"
source scripts/single_franka/remote_env.sh
export EXPO_RUN_NAME="${EXPO_RUN_NAME:-single_franka_rtc5999_$(date +%Y%m%d_%H%M%S)}"
exec bash scripts/lemon/with_blackwell_runtime.sh bash scripts/single_franka/run_server.sh \
  --config=configs/model/expo_single_franka_rtc.py \
  --config_task=configs/task/single_franka_rtc.py --replan_steps=8 --delay=0 --replay_capacity=100000 \
  --batch_size=64 --utd_ratio=20 --transitions_per_update=40 --replay_prefetch_batches=1 \
  --learner_timing=staged "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export EXPO_SFT_CHECKPOINT="${EXPO_SFT_CHECKPOINT:-$PWD/.deploy/checkpoints/cup_franka_10000}"
export EXPO_DATASET="${EXPO_DATASET:-$PWD/.deploy/sharpa-rl-preflight-20261202/initialization.npz}"
export EXPO_MODEL_CONFIG=configs/model/expo_single_franka_sharpa.py
export EXPO_TASK_CONFIG=configs/task/single_franka_sharpa.py
export EXPO_MAX_STEPS="${EXPO_MAX_STEPS:-60000}"
source scripts/single_franka/remote_env.sh
export EXPO_RUN_NAME="${EXPO_RUN_NAME:-sharpa29_batch10_$(date +%Y%m%d_%H%M%S)}"
exec bash scripts/lemon/with_blackwell_runtime.sh bash scripts/single_franka/run_server.sh \
  --batch_size=64 --utd_ratio=20 --transitions_per_update=0 \
  --collection_episodes_per_batch=10 --updates_per_batch=20 \
  --checkpoint_interval=0 --checkpoint_episode_interval=20 \
  --replay_capacity=100000 --replay_prefetch_batches=1 --learner_timing=staged "$@"

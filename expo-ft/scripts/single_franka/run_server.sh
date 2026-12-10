#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${EXPO_SFT_CHECKPOINT:?Set the existing cap checkpoint directory}"
: "${EXPO_DATASET:?Set the cap v2.1 dataset directory}"
export PYTHONPATH="$PWD:$PWD/expo_ft/agents/vla/openpi/src:$PWD/expo_ft/agents/vla/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${EXPO_PREALLOCATE:-false}"
export WANDB_MODE=offline
exec .venv/bin/python "${EXPO_TRAIN_ENTRY:-train_pi_robo_async.py}" \
  --config="${EXPO_MODEL_CONFIG:-configs/model/expo_single_franka.py}" \
  --config_task="${EXPO_TASK_CONFIG:-configs/task/single_franka_cap.py}" \
  --dataset_path="$EXPO_DATASET" --num_data=0 \
  --run_name="${EXPO_RUN_NAME:?Use a new run name}" \
  --output_dir=.deploy/single-franka/runs \
  --client_host=127.0.0.1 --client_port="${EXPO_PORT:-8102}" \
  --batch_size=8 --fsdp_devices=4 --utd_ratio=1 \
  --replan_steps=8 --delay=0 --offline_ratio=0 --replay_capacity=1000 \
  --max_steps="${EXPO_MAX_STEPS:-10000}" --checkpoint_model --checkpoint_buffer "$@"

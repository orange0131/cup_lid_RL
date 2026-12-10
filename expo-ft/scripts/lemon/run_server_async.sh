#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${EXPO_DATASET:?Set EXPO_DATASET to the continuous LeRobot dataset}"
: "${EXPO_DEMO_MANIFEST:?Set EXPO_DEMO_MANIFEST to audited episode outcomes/action provenance}"
export PYTHONPATH="$PWD:$PWD/expo_ft/agents/vla/openpi/src:$PWD/expo_ft/agents/vla/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# This launcher uses one host. Avoid link-local ansm0 bootstrap selection.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export WANDB_MODE="${WANDB_MODE:-offline}"
python -m scripts.lemon.preflight --dataset "$EXPO_DATASET" --require-training-deps
exec python train_pi_robo_async.py \
 --config=configs/model/expo_dual_ur_config.py \
 --config_task=configs/task/lemon_dual_ur.py \
 --dataset_path="$EXPO_DATASET" --num_data="${EXPO_NUM_DEMOS:-2}" \
 --run_name="${EXPO_RUN_NAME:-lemon_17500_expo}" --output_dir=./checkpoints/lemon \
 --client_host="${EXPO_BIND_HOST:-127.0.0.1}" --client_port="${EXPO_PORT:-8102}" \
 --batch_size="${EXPO_BATCH_SIZE:-8}" --fsdp_devices="${EXPO_FSDP_DEVICES:-4}" \
 --replan_steps=8 --delay=0 --offline_ratio=0 --utd_ratio="${EXPO_UTD_RATIO:-1}" \
 --replay_capacity="${EXPO_REPLAY_CAPACITY:-10000}" --max_steps="${EXPO_MAX_STEPS:-100000}" \
 --checkpoint_model --checkpoint_buffer --checkpoint_interval=1000 "$@"

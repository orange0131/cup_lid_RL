#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=, read -r -a training_gpus <<< "$CUDA_VISIBLE_DEVICES"
if [[ ${#training_gpus[@]} -ne 8 ]]; then
  printf 'Set CUDA_VISIBLE_DEVICES to eight GPU IDs for run_learner_8gpu.sh.\n' >&2
  exit 2
fi
exec bash scripts/single_franka/run_learner.sh --fsdp_devices=1 "$@"

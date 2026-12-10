#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3,4}"
export XLA_CLIENT_MEM_FRACTION="${XLA_CLIENT_MEM_FRACTION:-${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.95}}"
unset XLA_PYTHON_CLIENT_MEM_FRACTION
IFS=, read -r -a training_gpus <<< "$CUDA_VISIBLE_DEVICES"
if [[ ${#training_gpus[@]} -lt 2 ]]; then
  printf 'Select at least two healthy training GPUs.\n' >&2
  exit 2
fi
.venv/bin/python -m single_franka.gpu_preflight
export EXPO_RUN_NAME="${EXPO_RUN_NAME:-rtc5999_external_actor_${#training_gpus[@]}gpu_$(date +%Y%m%d_%H%M%S)}"
exec bash scripts/single_franka/run_rtc.sh --external_actor --fsdp_devices=2 "$@"

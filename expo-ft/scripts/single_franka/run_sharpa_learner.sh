#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3,4,5,6}"
export XLA_CLIENT_MEM_FRACTION="${XLA_CLIENT_MEM_FRACTION:-0.95}"
unset XLA_PYTHON_CLIENT_MEM_FRACTION
.venv/bin/python -m single_franka.gpu_preflight
exec bash scripts/single_franka/run_sharpa_rl.sh --external_actor --fsdp_devices=4 "$@"

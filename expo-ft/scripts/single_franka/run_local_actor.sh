#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
local_python="${EXPO_LOCAL_PYTHON:-/home/litchi/ZH/openpi/.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${EXPO_LOCAL_GPU:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1
export JAX_COMPILATION_CACHE_DIR="${EXPO_LOCAL_JAX_CACHE:-$PWD/.deploy/local-actor/jax-cache}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset EXPO_SYNTHETIC_VALIDATION
exec "$local_python" -m single_franka.local_actor \
  --checkpoint="${EXPO_LOCAL_CHECKPOINT:-/home/litchi/ZH/remote-2/checkpoints/pi05_single_RTC}" \
  --dataset="${EXPO_LOCAL_DATASET:-/home/litchi/ZH/remote-2/datasets-pi05/cap_lerobot_v2.1}" "$@"

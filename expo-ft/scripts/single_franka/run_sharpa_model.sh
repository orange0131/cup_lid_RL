#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
model_python="${EXPO_LOCAL_PYTHON:-/home/litchi/ZH/openpi/.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${EXPO_LOCAL_GPU:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_COMPILATION_CACHE_DIR="${EXPO_LOCAL_JAX_CACHE:-$PWD/.deploy/sharpa-model/jax-cache}"
exec "$model_python" -m single_franka.serve_sharpa \
  --checkpoint="${EXPO_LOCAL_CHECKPOINT:-/home/litchi/下载/cap_franka_15000}" "$@"

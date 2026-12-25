#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f .dual-station ]] || { echo "Use a staged remote directory" >&2; exit 1; }
source .local/server.env
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TMPDIR="$PWD/tmp" UV_CACHE_DIR="$PWD/cache/uv" XDG_CACHE_HOME="$PWD/cache"
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export OPENPI_DATA_HOME="$PWD/cache/openpi" JAX_COMPILATION_CACHE_DIR="$PWD/cache/jax"
export XLA_PYTHON_CLIENT_PREALLOCATE=false NCCL_SOCKET_IFNAME=lo PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$(echo "$EXPO_SITE"/nvidia/*/lib | tr ' ' ':'):/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD:$PWD/expo-ft:$PWD/expo-ft/expo_ft/agents/vla/openpi/src:$PWD/expo-ft/expo_ft/agents/vla/openpi/packages/openpi-client/src"
export PATH="$PWD/.venv/bin:/usr/local/cuda-12.8/bin:$PATH"
case "${1:-}" in
  setup)
    uv venv --python "$EXPO_PYTHON" .venv
    uv pip install -r dual/server-requirements.txt
    echo "$EXPO_SITE" >.venv/lib/python3.11/site-packages/pi05-runtime.pth ;;
  inspect|learner|smoke)
    [[ "$1" != learner || -s work/confirmed-experts.json ]] || { echo "Missing confirmed expert IDs"; exit 1; }
    if [[ "$1" != inspect ]]; then
        (cd checkpoint; sha256sum --quiet -c ../checkpoint.sha256)
    fi
    lock=work/learner.lock
    if [[ "$1" == learner ]]; then lock=work/inbox.lock; fi
    exec flock -n "$lock" .venv/bin/python -m dual.learner "$1" ;;
  *) exit 2 ;;
esac

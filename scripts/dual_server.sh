#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f .dual-station ]] || { echo "Use a staged remote directory" >&2; exit 1; }
case "${1:-}" in
  setup)
    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python numpy==1.26.4
    exec uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128 ;;
  learner)
    : "${RL_GPUS:?Set four physical device indices}"
    [[ "$RL_GPUS" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]]
    [[ $(tr ',' '\n' <<< "$RL_GPUS" | sort -nu | wc -l) == 4 ]]
    export CUDA_VISIBLE_DEVICES="$RL_GPUS"
    exec flock -n work/learner.lock .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 -m dual.learner work ;;
  *) exit 2 ;;
esac

#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root/expo-ft"
export GIT_LFS_SKIP_SMUDGE=1
uv sync --frozen --python 3.11 --group test
uv pip install --python .venv/bin/python --no-deps \
  --target .deploy/blackwell-runtime nvidia-cudnn-cu12==9.8.0.87
uv pip install --python .venv/bin/python --no-deps \
  --target .deploy/blackwell-nccl nvidia-nccl-cu12==2.28.9
printf '%s\n' 'Model Python and pinned Blackwell libraries installed.' \
  'CUDA 12.8 system libraries are also required; set EXPO_CUDA_LIB_DIR if installed elsewhere.'

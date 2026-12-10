#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export EXPO_SFT_CHECKPOINT="${EXPO_SFT_CHECKPOINT:-$PWD/.deploy/checkpoints/cup_franka_10000}"
export EXPO_DATASET="${EXPO_DATASET:-$PWD/.deploy/sharpa-rl-preflight-20261202/initialization.npz}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:$PWD/expo_ft/agents/vla/openpi/src:$PWD/expo_ft/agents/vla/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
unset EXPO_SYNTHETIC_VALIDATION
.venv/bin/python -m single_franka.gpu_preflight
exec bash scripts/lemon/with_blackwell_runtime.sh .venv/bin/python -m single_franka.local_actor \
  --profile=sharpa --checkpoint="$EXPO_SFT_CHECKPOINT" --dataset="$EXPO_DATASET" \
  --learner_uri=ws://127.0.0.1:8102 --deployment_port=8103 --inference_stream_port=8104 \
  --output_dir=".deploy/remote-actor/${EXPO_RUN_NAME:-$(date +%Y%m%d_%H%M%S)}" "$@"

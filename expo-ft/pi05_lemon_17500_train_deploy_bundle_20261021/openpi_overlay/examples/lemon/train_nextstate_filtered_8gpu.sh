#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source .venv/venv/bin/activate
export TMPDIR=/mnt/data/users/haomin/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_LEROBOT_HOME="$PWD/data/lerobot"
export HF_HOME="$PWD/.cache/huggingface"
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.95}"
export WANDB_MODE=online
printf 'CUDA_VISIBLE_DEVICES=%s; XLA_PYTHON_CLIENT_MEM_FRACTION=%s\n' "$CUDA_VISIBLE_DEVICES" "$XLA_PYTHON_CLIENT_MEM_FRACTION"
CONFIG=pi05_lemon_arm12_nextstate_filtered
STATS="assets/$CONFIG/ur_o30/lemon_wrist_nextstate_no_stationary/norm_stats.json"
python -c 'import jax; devices = jax.devices(); assert len(devices) == 8 and all(d.platform == "gpu" for d in devices), devices; print(devices)'
if [[ ! -f "$STATS" ]]; then
  JAX_PLATFORMS=cpu python scripts/compute_norm_stats.py --config-name "$CONFIG"
fi
exec python scripts/train.py "$CONFIG" --exp-name "${1:-lemon_arm12_nextstate_filtered_8gpu_20k}" --batch-size 64 "${@:2}"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
role=$1; shift
case "$role" in
    setup) exec python3 -m dual.setup "$@" ;;
    bundle|upload|push-reviewed|fetch-editor) exec python3 -m dual.transfer "$role" ;;
    review) exec .local/station/.venv/bin/python -m dual.replay "$@" ;;
esac
cd .local/station
source deploy/fr3_sharpa_runtime/env.sh
export SHARPA_MODEL_PROFILE=full-delta SHARPA_FULL_DELTA_PORT=19769
export SHARPA_FULL_DELTA_CHECKPOINT="$(realpath .deployment/checkpoints/shaketea14999/step-14999)"
case "$role" in
    test) exec "$SHARPA_PYTHON" -m pytest -q -s ../../tests/test_dual.py ;;
    ui) export CUDA_VISIBLE_DEVICES="${DUAL_LOCAL_GPU:-0}"; exec bash deploy/fr3_sharpa_control/ui.sh --port 8876 ;;
    pedal) exec "$SHARPA_ROS_PROJECT/.pixi/envs/ros2/bin/python" -m dual.pedal ;;
    check)
        "$SHARPA_ROS_PROJECT/.pixi/envs/ros2/bin/python" -m dual.inputs
        "$SHARPA_PYTHON" -m dual.check ;;
    probe) exec "$SHARPA_PYTHON" -m dual.check --probe ;;
    *) exit 2 ;;
esac

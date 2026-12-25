#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
role=$1; shift
if [[ -f .local/remote.env ]]; then source .local/remote.env; fi
case "$role" in
    setup) exec python3 -m dual.setup "$@" ;;
    rounds) exec python3 -m dual.rounds ;;
    bundle|upload|push-reviewed|fetch-policy) exec python3 -m dual.transfer "$role" ;;
    batch-test)
        export PYTHONPATH="$PWD/.local/expo-deps:$PWD/expo-ft:$PWD/expo-ft/expo_ft/agents/vla/openpi/src:$PWD/expo-ft/expo_ft/agents/vla/openpi/packages/openpi-client/src"
        export JAX_PLATFORMS=cpu
        exec .local/station/.venv/bin/python -m pytest -q tests/test_collection_batch.py \
            expo-ft/tests/test_batch_collection.py expo-ft/tests/test_update_schedule.py ;;
    actor-deps) exec uv pip install --python .local/station/.venv/bin/python --target .local/expo-deps --no-deps tensorflow-probability==0.25.0 gast==0.7.0 ;;
    review|review-loop)
        if [[ $role == review-loop ]]; then set -- --watch "$@"; fi
        root="$PWD"
        source .local/station/deploy/fr3_sharpa_runtime/env.sh
        export PYTHONPATH="$root:$root/expo-ft:$PYTHONPATH"
        exec pixi run --locked --manifest-path "$SHARPA_ROS_PROJECT/pixi.toml" -e ros2 \
            bash -c 'source "$1"; shift; exec python -m dual.replay "$@"' -- "$SHARPA_ROOT/.deployment/sharpa_ros_messages/install/setup.bash" "$@" ;;
esac
cd .local/station
source deploy/fr3_sharpa_runtime/env.sh
export SHARPA_MODEL_PROFILE=full-delta SHARPA_FULL_DELTA_PORT=19769
export SHARPA_FULL_DELTA_CHECKPOINT="$(realpath .deployment/checkpoints/shaketea14999/step-14999)"
case "$role" in
    actor-test)
        export CUDA_VISIBLE_DEVICES="${DUAL_LOCAL_GPU:-0}" JAX_COMPILATION_CACHE_DIR="$PWD/../jax-cache"
        exec "$SHARPA_PYTHON" -u ../../tests/expo_actor_smoke.py ;;
    test) exec "$SHARPA_PYTHON" -m pytest -q -s ../../tests/test_dual.py ../../tests/test_sharpa_rx.py ../../tests/test_sharpa_settings.py ../../tests/test_lid_policy.py ../../tests/test_rounds.py ../../tests/test_head_camera.py ../../tests/test_wrist_recovery.py ;;
    ui) export CUDA_VISIBLE_DEVICES="${DUAL_LOCAL_GPU:-0}" JAX_COMPILATION_CACHE_DIR="$PWD/../jax-cache"; exec bash deploy/fr3_sharpa_control/ui.sh --port 8876 ;;
    sharpa-check) exec "$SHARPA_ROS_PROJECT/.pixi/envs/ros2/bin/python" -m dual.sharpa_rx "$@" ;;
    gello-check) exec "$SHARPA_ROS_PROJECT/.pixi/envs/ros2/bin/python" -m dual.gello_check "$@" ;;
    pedal) exec "$SHARPA_ROS_PROJECT/.pixi/envs/ros2/bin/python" -m dual.pedal ;;
    check)
        "$SHARPA_ROS_PROJECT/.pixi/envs/ros2/bin/python" -m dual.inputs
        "$SHARPA_PYTHON" -m dual.check ;;
    probe) exec "$SHARPA_PYTHON" -m dual.check --probe ;;
    *) exit 2 ;;
esac

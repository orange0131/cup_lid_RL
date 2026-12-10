#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${EXPO_UR_DRIVER_CONFIG:?Set bridge JSON explicitly: mock or bundle ROS driver}"
export PYTHONPATH="$PWD:$PWD/expo_ft/agents/vla/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
exec python -m client.run_client --config-task-path=configs/task/lemon_dual_ur.py \
 --host="${EXPO_SERVER_HOST:-127.0.0.1}" --port="${EXPO_PORT:-8102}" "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/single_franka/remote_env.sh
export EXPO_RUN_NAME="${EXPO_RUN_NAME:-single_franka_shadow_$(date +%Y%m%d_%H%M%S)}"
export EXPO_SYNTHETIC_VALIDATION=1
exec bash scripts/lemon/with_blackwell_runtime.sh \
  bash scripts/single_franka/run_server.sh --offline_smoke_steps=2 --shadow_rpc "$@"

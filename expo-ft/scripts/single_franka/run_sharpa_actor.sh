#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export EXPO_LOCAL_CHECKPOINT="${EXPO_LOCAL_CHECKPOINT:-/home/litchi/expo-ft/cup_franka_10000}"
export EXPO_LOCAL_DATASET="${EXPO_LOCAL_DATASET:-/home/litchi/expo-ft/li-agent-mono/.deploy/sharpa-rl-validation-20261202/initialization.npz}"
exec bash scripts/single_franka/run_local_actor.sh --profile=sharpa "$@"

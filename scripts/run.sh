#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ${1:-} == --help || $# -eq 0 ]]; then
  printf '%s\n' 'Usage: bash scripts/run.sh {hardware|hand|glove|learner|tunnel|actor|rollout|teleop|home} [extra args]'
  exit 0
fi
if [[ ! -f "$repo_root/.local/environment.sh" ]]; then
  printf '%s\n' 'Run python3 scripts/configure_machine.py first; see docs/deployment.md.' >&2
  exit 2
fi
source "$repo_root/.local/environment.sh"
role="$1"
shift
robot_root="$repo_root/li-agent-mono"
model_root="$repo_root/expo-ft"
export LIA_HOME="$robot_root/.lia"
case "$role" in
  learner)
    cd "$model_root"
    exec bash scripts/single_franka/run_sharpa_learner.sh "$@"
    ;;
  actor)
    cd "$model_root"
    exec bash scripts/single_franka/run_sharpa_actor.sh --learner_uri=ws://127.0.0.1:18102 --deployment_port=8102 "$@"
    ;;
  tunnel)
    exec ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
      -L 127.0.0.1:18102:127.0.0.1:8102 "$EXPO_LEARNER_HOST" "$@"
    ;;
  hardware)
    cd "$robot_root"
    exec pixi run --locked -e expo-ft expo-hardware start_hands:=false active_arms:=left "$@"
    ;;
  hand)
    cd "$robot_root"
    exec pixi run --locked -e expo-ft ros2 run sharpa_driver sharpa_driver --ros-args \
      -p hand_side:=left -p serial:=C5549534C555 -p publish_tactile:=false -p stop_on_command_timeout_s:=0.5 "$@"
    ;;
  glove)
    cd "$robot_root"
    exec pixi run --locked -e expo-ft python -m lia_robots.teleop.manus_sharpa --settings "$EXPO_MANUS_SETTINGS" "$@"
    ;;
  rollout)
    cd "$robot_root"
    export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
    exec pixi run --locked -e expo-ft python lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
      --config "$EXPO_CLIENT_CONFIG" --uri ws://127.0.0.1:8102 --mode train --reward jev \
      --reward-settings data/rewards/single_franka_two_lid_sharpa.jev.json --gello-settings "$EXPO_GELLO_SETTINGS" "$@"
    ;;
  teleop)
    cd "$robot_root"
    exec pixi run --locked -e expo-ft python -m lia_workbench.experiments.expo_gello \
      --config "$EXPO_CLIENT_CONFIG" --gello-settings "$EXPO_GELLO_SETTINGS" --seconds 0 "$@"
    ;;
  home)
    cd "$robot_root"
    exec pixi run --locked -e expo-ft python lia-workbench/lia_workbench/experiments/expo-ft/deploy_sharpa.py home \
      --config "$EXPO_CLIENT_CONFIG" "$@"
    ;;
  *)
    printf 'Unknown role: %s\n' "$role" >&2
    exit 2
    ;;
esac

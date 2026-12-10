#!/usr/bin/env bash
set -eo pipefail

_dual_ur_ui_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# The two-driver launch and every UI ROS client must use the same DDS domain.
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-44}"
source "${_dual_ur_ui_root}/setup_env.sh"

exec python "${_dual_ur_ui_root}/dual_ur_control_ui.py" "$@"

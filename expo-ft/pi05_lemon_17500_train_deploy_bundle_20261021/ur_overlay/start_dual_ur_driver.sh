#!/usr/bin/env bash
set -eo pipefail

_dual_ur_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${_dual_ur_project_root}/setup_env.sh"
set -u

_dual_ur_rtprio="$(ulimit -r)"
if [[ "${_dual_ur_rtprio}" != unlimited ]] && (( _dual_ur_rtprio < 50 )); then
    if [[ "${1:-}" == "--realtime-session" ]]; then
        echo "Realtime scheduling is unavailable after opening a new login session." >&2
        exit 1
    fi
    echo "Realtime scheduling is unavailable here (rtprio=${_dual_ur_rtprio}); opening a realtime login session."
    exec sudo -n -iu "${USER}" env ROS_DOMAIN_ID="${ROS_DOMAIN_ID}" \
        "${_dual_ur_project_root}/start_dual_ur_driver.sh" --realtime-session "$@"
fi
if [[ "${1:-}" == "--realtime-session" ]]; then
    shift
fi

_dual_ur_driver_pids="$(
    pgrep -f '/opt/ros/jazzy/bin/ros2 launch .*ur.*control.*launch.py' || true
)"
if [[ -n "${_dual_ur_driver_pids}" ]]; then
    echo "An existing UR launch process was found (PID: ${_dual_ur_driver_pids//$'\n'/, })." >&2
    echo "Stop its terminal with Ctrl+C before starting the dual driver." >&2
    exit 1
fi

_dual_ur_lock="/tmp/ur_dual_driver.lock"
exec 9>"${_dual_ur_lock}"
if ! flock -n 9; then
    echo "The dual UR driver is already running." >&2
    exit 1
fi

if ros2 node list 2>/dev/null | grep -Eq '^/(left|right)/controller_manager$'; then
    echo "ROS already contains a namespaced UR controller manager." >&2
    echo "Stop the existing dual driver before restarting it." >&2
    exit 1
fi

echo "Starting selected UR Driver stack in ROS_DOMAIN_ID=${ROS_DOMAIN_ID}"
_dual_ur_enable_left=true
_dual_ur_enable_right=true
for _dual_ur_arg in "$@"; do
    case "${_dual_ur_arg}" in
        enable_left:=false) _dual_ur_enable_left=false ;;
        enable_right:=false) _dual_ur_enable_right=false ;;
    esac
done
if [[ "${_dual_ur_enable_left}" == true ]]; then
    echo "left : ur5e@172.16.0.8  namespace=/left  joints=left_*"
fi
if [[ "${_dual_ur_enable_right}" == true ]]; then
    echo "right: ur5e@172.16.0.5  namespace=/right joints=right_*"
fi
echo "Each selected pendant must be in Remote Control mode (headless Driver)."

exec ros2 launch "${_dual_ur_project_root}/launch/dual_ur_control.launch.py" "$@"

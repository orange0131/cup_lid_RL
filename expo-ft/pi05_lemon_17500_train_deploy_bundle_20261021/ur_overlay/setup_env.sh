#!/usr/bin/env bash
# Load ROS 2 Jazzy, the project venv and the unchanged Linker Hand workspace.

_ur_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -r /opt/ros/jazzy/setup.bash ]]; then
    echo "Missing ROS 2 Jazzy: /opt/ros/jazzy/setup.bash" >&2
    return 1 2>/dev/null || exit 1
fi

source /opt/ros/jazzy/setup.bash

if [[ ! -r "${_ur_project_root}/.venv/bin/activate" ]]; then
    echo "Missing project virtual environment: ${_ur_project_root}/.venv" >&2
    echo "Create it with: /usr/bin/python3 -m venv --system-site-packages .venv" >&2
    return 1 2>/dev/null || exit 1
fi

source "${_ur_project_root}/.venv/bin/activate"

if [[ -r "${_ur_project_root}/Linker_Hand_O30_ROS2_SDK/install/setup.bash" ]]; then
    source "${_ur_project_root}/Linker_Hand_O30_ROS2_SDK/install/setup.bash"
fi

export PYTHONPATH="${_ur_project_root}${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="/usr/local/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# The UR dual-arm launch, UI and camera drivers share the site's DDS domain.
# Keep this default here as well as in start_dual_ur_ui.sh so a direct
# `source ./setup_env.sh` uses the same graph instead of silently seeing zero
# camera topics.
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-44}"
# Two UR drivers, two hand drivers and three camera containers share this
# workstation. Disable Fast DDS shared-memory port locking so a stale process
# cannot hide otherwise healthy ROS publishers from the UI.
export RMW_FASTRTPS_USE_SHM="${RMW_FASTRTPS_USE_SHM:-0}"
export UR_ROBOT_IP="${UR_ROBOT_IP:-172.16.0.8}"
export UR_TYPE="${UR_TYPE:-ur5e}"

if ! ros2 pkg prefix ur_robot_driver >/dev/null 2>&1; then
    echo "Missing official UR driver: sudo apt install ros-jazzy-ur-robot-driver" >&2
    return 1 2>/dev/null || exit 1
fi

unset _ur_project_root

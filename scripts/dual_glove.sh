#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
source "$root/.local/station/deploy/fr3_sharpa_runtime/env.sh"
read_local() {
    awk -F= -v key="$1" '$1 == key {sub(/^[^=]*=/,"");gsub(/\r/,"");print;exit}' "$SHARPA_GELLO_REPO/docker/.env"
}
cpus="$(read_local HOUSEKEEPING_CPUSET)"
ROS_DOMAIN_ID="$(read_local TELEOP_ROS_DOMAIN_ID)"
MANUS_NATIVE_LIBRARY="$(read_local MANUS_NATIVE_LIBRARY)"
MANUS_CALIBRATION_DIRECTORY="$(read_local MANUS_CALIBRATION_DIRECTORY)"
[[ "$ROS_DOMAIN_ID" =~ ^[0-9]+$ && -n "$cpus" && -f "$MANUS_NATIVE_LIBRARY" && -d "$MANUS_CALIBRATION_DIRECTORY" ]]
export ROS_DOMAIN_ID MANUS_NATIVE_LIBRARY MANUS_CALIBRATION_DIRECTORY
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1
export CYCLONEDDS_URI="file://$SHARPA_GELLO_REPO/config/cyclonedds.xml"
cd "$SHARPA_ROS_PROJECT"
exec taskset -c "$cpus" pixi run --locked -e ros2 bash -c '
source ros2/install/setup.bash || exit 1
exec ros2 launch "$@"' -- "$root/dual/glove.launch.py" "$@"

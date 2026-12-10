# RoboStack activates Humble; add only this Pixi environment's local ROS overlay.
_lia_ros_flavour=pixi-humble
if [ "${PIXI_ENVIRONMENT_NAME:-}" = expo-ft ]; then
    _lia_ros_flavour=expo-ft
fi
_lia_ros_install="$PIXI_PROJECT_ROOT/ros2/install/$_lia_ros_flavour"
if [ -f "$_lia_ros_install/local_setup.bash" ]; then
    source "$_lia_ros_install/local_setup.bash"
fi

# Keep all colcon commands, including test-result, out of the repository root.
export COLCON_LOG_PATH="$PIXI_PROJECT_ROOT/ros2/log/$_lia_ros_flavour"
unset _lia_ros_install _lia_ros_flavour

"""Run the existing left Sharpa and official right G20 drivers as two processes."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_hands(context):
    left = context.launch_configurations.get("start_left", "true") == "true"
    right = context.launch_configurations.get("start_right", "true") == "true"
    serial = (
        LaunchConfiguration("sharpa_serial").perform(context).strip() if left else ""
    )
    if left and not serial:
        raise ValueError("sharpa_serial must identify the physical left hand")
    nodes = [
        Node(
            package="sharpa_driver",
            executable="sharpa_driver",
            output="screen",
            parameters=[
                {
                    "hand_side": "left",
                    "serial": serial,
                    "speed_coefficient": float(
                        LaunchConfiguration("sharpa_speed").perform(context)
                    ),
                    "current_coefficient": float(
                        LaunchConfiguration("sharpa_current").perform(context)
                    ),
                    "command_topic": "/sharpa/left/command",
                    "state_topic": "/sharpa/left/joint_states",
                }
            ],
        ),
        Node(
            package="linker_hand_ros2_sdk",
            executable="linker_hand_sdk",
            output="screen",
            parameters=[
                {
                    "hand_type": "right",
                    "hand_joint": "G20",
                    "is_touch": False,
                    "can": LaunchConfiguration("g20_can").perform(context),
                }
            ],
        ),
    ]
    return ([nodes[0]] if left else []) + ([nodes[1]] if right else [])


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("start_left", default_value="true"),
            DeclareLaunchArgument("start_right", default_value="true"),
            DeclareLaunchArgument(
                "sharpa_serial",
                default_value="",
                description="Serial of the physical left Sharpa; required when start_left=true.",
            ),
            DeclareLaunchArgument("sharpa_speed", default_value="0.3"),
            DeclareLaunchArgument("sharpa_current", default_value="0.6"),
            DeclareLaunchArgument("g20_can", default_value="can0"),
            OpaqueFunction(function=launch_hands),
        ]
    )

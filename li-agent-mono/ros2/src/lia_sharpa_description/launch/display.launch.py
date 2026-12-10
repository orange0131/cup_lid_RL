"""Display a standalone official Sharpa Wave wave_01; no hardware driver is started."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def launch_setup(context):
    share = Path(get_package_share_directory("lia_sharpa_description"))
    side = LaunchConfiguration("side").perform(context)
    prefix = LaunchConfiguration("prefix").perform(context)
    description = xacro.process_file(
        str(share / "urdf/hand.urdf.xacro"),
        mappings={"side": side, "prefix": prefix},
    ).toxml()
    root = {"left": "left_hand_C_MC", "right": "right_hand_C_MC"}[side]
    return [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": description}],
            output="screen",
        ),
        Node(
            package="joint_state_publisher",
            executable="joint_state_publisher",
            parameters=[{"robot_description": description}],
            output="screen",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", str(share / "rviz/display.rviz"), "-f", prefix + root],
            condition=IfCondition(LaunchConfiguration("use_rviz")),
            output="screen",
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "side", default_value="left", choices=["left", "right"]
            ),
            DeclareLaunchArgument(
                "prefix",
                default_value="",
                description="Prefix for every link and joint.",
            ),
            DeclareLaunchArgument(
                "use_rviz", default_value="true", choices=["true", "false"]
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )

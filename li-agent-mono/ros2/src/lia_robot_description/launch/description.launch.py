from pathlib import Path

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    share_dir = Path(get_package_share_directory("lia_robot_description"))
    model = LaunchConfiguration("robot_model").perform(context)
    xacro_file = share_dir / "robots" / model / f"{model}.urdf.xacro"
    mappings = {
        "hand": LaunchConfiguration("hand").perform(context),
        "ros2_control": LaunchConfiguration("ros2_control").perform(context),
        "use_fake_hardware": LaunchConfiguration("use_fake_hardware").perform(context),
    }
    if model != "lia_dual_fr3" and mappings["hand"].lower() in ("true", "1"):
        raise ValueError(
            "hand selects the Franka gripper; select the bare model or disable hand"
        )
    robot_description = xacro.process_file(
        str(xacro_file), mappings=mappings
    ).toprettyxml(indent="  ")

    return [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="lia_robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_description}],
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot_model",
                default_value="lia_dual_fr3",
                choices=[
                    "lia_dual_fr3",
                    "lia_dual_fr3_sharpa",
                    "lia_dual_fr3_wuji",
                ],
            ),
            DeclareLaunchArgument("hand", default_value="false"),
            DeclareLaunchArgument("ros2_control", default_value="false"),
            DeclareLaunchArgument("use_fake_hardware", default_value="false"),
            OpaqueFunction(function=launch_setup),
        ]
    )

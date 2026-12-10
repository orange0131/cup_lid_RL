"""Launch the lia-robots publisher without starting any device or scene."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_installation(context):
    config = LaunchConfiguration("robot_config_file").perform(context)
    params_file = LaunchConfiguration("params_file").perform(context)
    if not Path(config).is_absolute():
        raise ValueError("robot_config_file must be absolute")
    parameters = []
    if params_file:
        if not Path(params_file).is_absolute():
            raise ValueError("params_file must be absolute")
        parameters.append(params_file)
    parameters.append({"robot_config_file": config})
    return [
        Node(
            package="lia_scene_calibration",
            executable="installation-tf-publisher",
            name="lia_robot_calibration",
            output="screen",
            parameters=parameters,
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot_config_file",
                description="Absolute fixed Robot instance YAML with calibration_file.",
            ),
            DeclareLaunchArgument(
                "params_file",
                default_value="",
                description="Optional absolute ROS parameters file declaring already_published_children.",
            ),
            OpaqueFunction(function=launch_installation),
        ]
    )

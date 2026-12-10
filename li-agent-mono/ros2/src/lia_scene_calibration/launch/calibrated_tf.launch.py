from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params_file = LaunchConfiguration("params_file")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                description="ROS parameter file for the selected installation.",
            ),
            DeclareLaunchArgument(
                "calibration_dir",
                description="Absolute external directory containing extrinsics.json.",
            ),
            Node(
                package="lia_scene_calibration",
                executable="scene-tf-publisher",
                name="lia_scene_tf_publisher",
                output="screen",
                parameters=[
                    params_file,
                    {"calibration_dir": LaunchConfiguration("calibration_dir")},
                ],
            ),
            Node(
                package="lia_scene_calibration",
                executable="tabletop-scene-publisher",
                name="lia_tabletop_scene_publisher",
                output="screen",
                parameters=[params_file],
            ),
        ]
    )

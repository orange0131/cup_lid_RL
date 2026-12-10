#!/usr/bin/env python3
"""Start one O30i hand; read-only and no startup motion by default."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    hand_type = LaunchConfiguration('hand_type')
    return LaunchDescription([
        DeclareLaunchArgument('hand_type', default_value='left'),
        DeclareLaunchArgument('canfd_device', default_value='0'),
        DeclareLaunchArgument('comm_type', default_value='libcanbus'),
        DeclareLaunchArgument('channel', default_value='can0'),
        DeclareLaunchArgument('read_only', default_value='true'),
        DeclareLaunchArgument('move_on_startup', default_value='false'),
        DeclareLaunchArgument('is_touch', default_value='false'),
        DeclareLaunchArgument('touch_rate', default_value='30.0'),
        Node(
            package='linker_hand_o30i_ros2_sdk',
            executable='linker_hand_o30i_ros2_sdk',
            namespace=hand_type,
            name='linker_hand_o30i',
            output='screen',
            parameters=[{
                'hand_type': hand_type,
                'hand_joint': 'O30I',
                'is_touch': ParameterValue(
                    LaunchConfiguration('is_touch'), value_type=bool),
                'canfd_device': ParameterValue(
                    LaunchConfiguration('canfd_device'), value_type=int),
                'comm_type': LaunchConfiguration('comm_type'),
                'channel': LaunchConfiguration('channel'),
                'bitrate': 1000000,
                'dbitrate': 5000000,
                'auto_setup': True,
                'read_only': ParameterValue(
                    LaunchConfiguration('read_only'), value_type=bool),
                'move_on_startup': ParameterValue(
                    LaunchConfiguration('move_on_startup'), value_type=bool),
                'state_rate': 45.0,
                'touch_rate': ParameterValue(
                    LaunchConfiguration('touch_rate'), value_type=float),
                'touch_fingers': [1, 2, 3, 4, 5],
                'touch_publish_matrix': True,
            }],
        ),
    ])

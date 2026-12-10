#!/usr/bin/env python3 
# -*- coding: utf-8 -*-
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('hand_type', default_value='right', choices=['left', 'right']),
        DeclareLaunchArgument('frame_id', default_value='-1',
                              description='CAN ID: -1 uses right=1 / left=2'),
        DeclareLaunchArgument('canfd_device', default_value='0'),
        DeclareLaunchArgument('comm_type', default_value='socketcan'),
        DeclareLaunchArgument('channel', default_value='can0'),
        DeclareLaunchArgument('bitrate', default_value='1000000'),
        DeclareLaunchArgument('dbitrate', default_value='5000000'),
        DeclareLaunchArgument('auto_setup', default_value='true'),
        DeclareLaunchArgument('initialize_pose', default_value='false',
                              description='Send initial position, velocity and torque on startup'),
        Node(
            package='linker_hand_o30_ros2_sdk',
            executable='linker_hand_o30_ros2_sdk',
            name='linker_hand_o30_ros2_sdk',
            output='screen',
            parameters=[{
                'hand_type': LaunchConfiguration('hand_type'),
                'frame_id': ParameterValue(LaunchConfiguration('frame_id'), value_type=int),
                'initialize_pose': ParameterValue(LaunchConfiguration('initialize_pose'), value_type=bool),
                'hand_joint': "O30", # O30 字母为大写
                'is_touch': False, # 配置Linker Hand灵巧手是否有压力传感器 True | False
                'canfd_device': ParameterValue(LaunchConfiguration('canfd_device'), value_type=int),
                'comm_type': LaunchConfiguration('comm_type'),
                # 以下四项仅 comm_type='socketcan' 时生效：
                'channel': LaunchConfiguration('channel'),
                'bitrate': ParameterValue(LaunchConfiguration('bitrate'), value_type=int),
                'dbitrate': ParameterValue(LaunchConfiguration('dbitrate'), value_type=int),
                'auto_setup': ParameterValue(LaunchConfiguration('auto_setup'), value_type=bool),
            }],
        ),
    ])

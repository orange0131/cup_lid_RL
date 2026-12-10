#!/usr/bin/env python3
"""Start both O30i hands in a safe, read-only hardware-monitoring mode."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _hand_node(side, device_argument, comm_type_argument, channel_argument):
    return Node(
        package='linker_hand_o30i_ros2_sdk',
        executable='linker_hand_o30i_ros2_sdk',
        namespace=side,
        name='linker_hand_o30i',
        output='screen',
        parameters=[{
            'hand_type': side,
            'hand_joint': 'O30I',
            'is_touch': ParameterValue(
                LaunchConfiguration(f'{side}_is_touch'), value_type=bool),
            'canfd_device': ParameterValue(
                LaunchConfiguration(device_argument), value_type=int),
            'comm_type': ParameterValue(
                LaunchConfiguration(comm_type_argument), value_type=str),
            'channel': ParameterValue(
                LaunchConfiguration(channel_argument), value_type=str),
            'bitrate': 1000000,
            'dbitrate': 5000000,
            # SocketCAN interfaces, when used, are configured once by the
            # host.  The container deliberately has no CAP_NET_ADMIN.
            'auto_setup': False,
            'read_only': ParameterValue(
                LaunchConfiguration(f'{side}_read_only'), value_type=bool),
            'move_on_startup': False,
            'state_rate': 45.0,
            'touch_rate': ParameterValue(
                LaunchConfiguration(f'{side}_touch_rate'), value_type=float),
            'touch_fingers': [1, 2, 3, 4, 5],
            'touch_publish_matrix': True,
        }],
    )


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'left_canfd_device', default_value='1',
            description='Vendor libcanbus device index for the physical left hand'),
        DeclareLaunchArgument(
            'right_canfd_device', default_value='0',
            description='Vendor libcanbus device index for the physical right hand'),
        DeclareLaunchArgument(
            'left_comm_type', default_value='libcanbus',
            description='Communication backend for the physical left hand'),
        DeclareLaunchArgument(
            'right_comm_type', default_value='libcanbus',
            description='Communication backend for the physical right hand'),
        DeclareLaunchArgument(
            'left_channel', default_value='0',
            description='Vendor libcanbus hardware channel for the physical left hand'),
        DeclareLaunchArgument(
            'right_channel', default_value='0',
            description='Vendor libcanbus hardware channel for the physical right hand'),
        DeclareLaunchArgument(
            'left_is_touch', default_value='true',
            description='Expose touch topics for the TSSP_JZG left hand'),
        DeclareLaunchArgument(
            'right_is_touch', default_value='true',
            description='Expose touch topics for the TSSP_JZG right hand'),
        DeclareLaunchArgument(
            'left_touch_rate', default_value='30.0',
            description='Target continuous tactile publication rate for the left hand'),
        DeclareLaunchArgument(
            'right_touch_rate', default_value='30.0',
            description='Target continuous tactile publication rate for the right hand'),
        DeclareLaunchArgument(
            'read_only', default_value='true',
            description='Legacy default applied to both per-hand read-only arguments'),
        DeclareLaunchArgument(
            'left_read_only', default_value=LaunchConfiguration('read_only'),
            description='Reject all commands sent to the physical left hand'),
        DeclareLaunchArgument(
            'right_read_only', default_value=LaunchConfiguration('read_only'),
            description='Reject all commands sent to the physical right hand'),
        _hand_node(
            'left', 'left_canfd_device', 'left_comm_type', 'left_channel'),
        _hand_node(
            'right', 'right_canfd_device', 'right_comm_type', 'right_channel'),
    ])

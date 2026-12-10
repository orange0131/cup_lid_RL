"""EXPO station: selected FR3v2 arms, O30i hands and three Orbbec cameras."""

from pathlib import Path
import runpy

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
import yaml

machine = runpy.run_path(str(Path(__file__).with_name("machine.py")))
include, supervise = machine["include"], machine["supervise"]


def compose(context):
    path = Path(LaunchConfiguration("station_config").perform(context))
    station = yaml.safe_load(path.read_text())
    actions = [supervise(completion_nodes=(("controller_manager", "spawner"),))]
    enabled = lambda key: LaunchConfiguration(key).perform(context) == "true"
    if enabled("start_arms"):
        addresses = [station["arms"][side] for side in ("left", "right")]
        if len(set(addresses)) != 2 or not all(addresses):
            raise ValueError("EXPO requires two distinct arm addresses")
        actions.append(
            include(
                "lia_moveit",
                "moveit.launch.py",
                robot_model="lia_dual_fr3",
                robot_ips=repr(addresses),
                use_fake_hardware=False,
                separate_controller_managers=True,
                active_arms=LaunchConfiguration("active_arms").perform(context),
                start_arm_controllers=enabled("start_arm_controllers"),
                start_move_group=False,
                supervised=True,
                use_rviz=False,
                **station["mounts"],
            )
        )
    if enabled("start_hands"):
        actions.append(
            include(
                "linker_hand_o30i_ros2_sdk",
                "dual_linker_hand_o30i.launch.py",
                read_only=enabled("hands_read_only"),
                **station["hands"],
            )
        )
    if enabled("start_cameras"):
        for index, (name, camera) in enumerate(station["cameras"].items()):
            actions.append(
                TimerAction(
                    period=float(index * 6),
                    actions=[
                        GroupAction(
                            scoped=True,
                            actions=[
                                SetEnvironmentVariable(
                                    "FASTRTPS_DEFAULT_PROFILES_FILE",
                                    PathJoinSubstitution(
                                        [
                                            FindPackageShare("lia_bringup"),
                                            "config",
                                            "fastdds_camera.xml",
                                        ]
                                    ),
                                ),
                                include(
                                    "orbbec_camera",
                                    camera["launch"],
                                    camera_name=name,
                                    time_domain="global",
                                    enable_sync_host_time=True,
                                    **camera["arguments"],
                                ),
                            ],
                        )
                    ],
                )
            )
        transform_args = []
        for key, value in station["cam0_transform"].items():
            transform_args.extend([f"--{key}", str(value)])
        actions.extend(
            [
                Node(
                    package="tf2_ros",
                    executable="static_transform_publisher",
                    name="expo_cam0_transform",
                    arguments=transform_args,
                ),
                Node(
                    package="image_proc",
                    executable="rectify_node",
                    name="expo_color_rectify",
                    remappings=[
                        ("image", "/cam0/color/image_raw"),
                        ("camera_info", "/cam0/color/camera_info"),
                        ("image_rect", "/cam0/color/image_rect"),
                    ],
                    parameters=[{"queue_size": 1}],
                ),
            ]
        )
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "active_arms",
                default_value="left",
                choices=["left", "right", "both"],
                description="Arm drivers to start; unselected arms are not connected.",
            ),
            DeclareLaunchArgument(
                "start_hands",
                default_value="false",
                choices=["true", "false"],
                description="Start the optional O30i hand drivers.",
            ),
            DeclareLaunchArgument(
                "station_config",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("lia_bringup"), "config", "expo_ft.yaml"]
                ),
            ),
            *[
                DeclareLaunchArgument(
                    key, default_value="true", choices=["true", "false"]
                )
                for key in (
                    "start_arms",
                    "start_cameras",
                    "start_arm_controllers",
                    "hands_read_only",
                )
            ],
            OpaqueFunction(function=compose),
        ]
    )

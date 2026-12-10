"""Start two or three Gemini 435Le cameras using the configured device identities."""

from pathlib import Path

import yaml

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def launch_cameras(context):
    config_path = LaunchConfiguration("config").perform(context)
    with open(config_path, encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict) or not isinstance(
        document.get("camera_bringup"), dict
    ):
        raise ValueError("Camera config requires a camera_bringup mapping")
    config = document["camera_bringup"]
    count = int(LaunchConfiguration("camera_count").perform(context))
    if count not in (2, 3):
        raise ValueError("camera_count must be 2 or 3")
    selectors = []
    for i in range(count):
        selection = {
            field: LaunchConfiguration(f"cam{i}_{field}").perform(context).strip()
            for field in ("usb_port", "serial_number")
        }
        # An explicit selector replaces this camera's configured selector.
        if not any(selection.values()):
            selection = {
                field: config.get(f"cam{i}_{field}", "") for field in selection
            }
            if not all(isinstance(value, str) for value in selection.values()):
                raise ValueError(f"cam{i} selectors must be strings")
            selection = {field: value.strip() for field, value in selection.items()}
        if sum(bool(value) for value in selection.values()) != 1:
            raise ValueError(
                f"cam{i} requires exactly one of usb_port or serial_number"
            )
        selectors.append(selection)
    for field in ("usb_port", "serial_number"):
        values = [entry[field] for entry in selectors if entry[field]]
        if len(values) != len(set(values)):
            raise ValueError(f"Camera {field} values must be distinct")

    actions = []
    for i, mode, delay in [
        *((i, "secondary_synced", 0.0) for i in range(1, count)),
        (0, "primary", 2.0),
    ]:
        params_file = LaunchConfiguration(f"cam{i}_params_file").perform(context)
        if not Path(params_file).is_file():
            raise ValueError(f"Camera parameter file not found: {params_file}")
        # Keep the scoped include inside the timer: its substitutions must be
        # evaluated when the timer fires, after parent scopes are restored.
        actions.append(
            TimerAction(
                period=delay,
                actions=[
                    GroupAction(
                        scoped=True,
                        actions=[
                            # The Pixi OpenCV build uses OpenMP. Two 32-thread image
                            # pipelines compete with the robot's control/feedback threads.
                            *[
                                SetEnvironmentVariable(name, "1")
                                for name in (
                                    "OMP_NUM_THREADS",
                                    "MKL_NUM_THREADS",
                                    "OPENBLAS_NUM_THREADS",
                                )
                            ],
                            IncludeLaunchDescription(
                                PythonLaunchDescriptionSource(
                                    PathJoinSubstitution(
                                        [
                                            FindPackageShare("orbbec_camera"),
                                            "launch",
                                            "gemini435_le.launch.py",
                                        ]
                                    )
                                ),
                                launch_arguments={
                                    "camera_name": f"cam{i}",
                                    **selectors[i],
                                    "config_file_path": str(
                                        Path(params_file).resolve()
                                    ),
                                    "device_num": str(count),
                                    "sync_mode": mode,
                                    "trigger_out_enabled": "true"
                                    if i == 0
                                    else "false",
                                    "log_level": "none",
                                    "log_file_name": f"camera_0{i}.log",
                                }.items(),
                            ),
                        ],
                    ),
                ],
            )
        )
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("camera_count", default_value="2"),
            DeclareLaunchArgument(
                "config",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("lia_bringup"),
                        "config",
                        "dual_435le.yaml",
                    ]
                ),
                description="YAML containing the two camera device identities.",
            ),
            *[
                DeclareLaunchArgument(
                    f"cam{i}_{field}",
                    default_value="",
                    description=f"Override cam{i} from config using {field}; provide only one selector per camera.",
                )
                for i in range(3)
                for field in ("usb_port", "serial_number")
            ],
            *[
                DeclareLaunchArgument(
                    f"cam{i}_params_file",
                    default_value=PathJoinSubstitution(
                        [
                            FindPackageShare("lia_bringup"),
                            "config",
                            filename,
                        ]
                    ),
                    description=f"Native Orbbec parameter YAML for cam{i}.",
                )
                for i, filename in enumerate(
                    (
                        "camera_params.yaml",
                        "camera_secondary_params.yaml",
                        "camera_secondary_params.yaml",
                    )
                )
            ],
            OpaqueFunction(function=launch_cameras),
        ]
    )

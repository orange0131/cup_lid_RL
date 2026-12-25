"""Manus and V4 inputs only. Never launch Sharpa drivers or arm controllers."""

from pathlib import Path
import os
import sys

from launch import LaunchDescription
from launch.actions import Shutdown
from launch_ros.actions import Node


def generate_launch_description():
    project = Path(os.environ["SHARPA_ROS_PROJECT"])
    calibration = Path(os.environ["MANUS_CALIBRATION_DIRECTORY"])
    library = Path(os.environ["MANUS_NATIVE_LIBRARY"])
    worker = project / ".pixi/envs/retarget-v4/bin/python"
    for file in (
        worker,
        library,
        calibration / "Calibration_left.mcal",
        calibration / "Calibration_right.mcal",
    ):
        if not file.is_file():
            raise FileNotFoundError(file)
    driver = Node(
        package="manus_driver",
        executable="manus_driver",
        name="manus_driver",
        output="screen",
        on_exit=Shutdown(),
        parameters=[
            dict(
                use_fake_hardware=False,
                backend="native",
                native_library=str(library),
                calibration_directory=str(calibration),
                publish_rate_hz=60.0,
                # Reliable mode waits for a separate sharpa_driver, absent with sdk_direct.
                reliable_keypoints=False,
                publish_left=True,
                publish_right=True,
            )
        ],
    )
    retarget = Node(
        executable=sys.executable,
        arguments=[str(Path(__file__).with_name("glove_limits.py"))],
        name="manus_sharpa_retarget",
        output="screen",
        on_exit=Shutdown(),
        parameters=[
            dict(
                enable_left=True,
                enable_right=True,
                backend="v4",
                v4_worker_python=str(worker),
                v4_filter_alpha=1.0,
                max_output_age_s=0.15,
                left_command_topic="/teleop/sharpa/left/target",
                right_command_topic="/teleop/sharpa/right/target",
            )
        ],
    )
    return LaunchDescription([driver, retarget])

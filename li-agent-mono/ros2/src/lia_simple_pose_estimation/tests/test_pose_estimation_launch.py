import os
import runpy
from pathlib import Path

import yaml
import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node


os.environ.setdefault("ROS_LOG_DIR", "/tmp/lia_test_ros_logs")
PACKAGE = Path(__file__).resolve().parents[1]


def test_launch_accepts_parameter_file_and_runtime_overrides():
    namespace = runpy.run_path(
        str(PACKAGE / "launch" / "simple_pose_estimation.launch.py")
    )
    description = namespace["generate_launch_description"]()
    arguments = [
        entity.name
        for entity in description.entities
        if isinstance(entity, DeclareLaunchArgument)
    ]

    assert arguments == [
        "params_file",
        "use_sim_time",
        "depth_image_topic",
        "camera_info_topic",
    ]


@pytest.mark.parametrize("clock", ["true", "false"])
def test_launch_expands_explicit_runtime_parameters(clock):
    description = runpy.run_path(
        str(PACKAGE / "launch" / "simple_pose_estimation.launch.py")
    )["generate_launch_description"]()
    context = LaunchContext()
    context.launch_configurations.update(
        use_sim_time=clock,
        depth_image_topic="/test/depth",
        camera_info_topic="/test/camera_info",
    )
    nodes = [
        child
        for entity in description.entities
        for child in (entity.visit(context) or [])
        if isinstance(child, Node)
    ]
    assert len(nodes) == 1


def test_default_parameters_use_registered_primary_camera_streams():
    config = yaml.safe_load(
        (PACKAGE / "config" / "simple_pose_estimation.yaml").read_text()
    )
    parameters = config["lia_simple_pose_estimator"]["ros__parameters"]

    assert parameters["depth_image_topic"] == "/cam0/depth/image_raw"
    assert parameters["camera_info_topic"] == "/cam0/color/camera_info"

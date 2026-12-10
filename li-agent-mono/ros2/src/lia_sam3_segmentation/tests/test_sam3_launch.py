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
    namespace = runpy.run_path(str(PACKAGE / "launch" / "sam3.launch.py"))
    description = namespace["generate_launch_description"]()
    arguments = [
        entity.name
        for entity in description.entities
        if isinstance(entity, DeclareLaunchArgument)
    ]

    assert arguments == [
        "params_file",
        "use_sim_time",
        "color_image_topic",
        "model_checkpoint_path",
    ]


@pytest.mark.parametrize("clock", ["true", "false"])
def test_launch_expands_explicit_runtime_parameters(clock):
    description = runpy.run_path(str(PACKAGE / "launch" / "sam3.launch.py"))[
        "generate_launch_description"
    ]()
    context = LaunchContext()
    context.launch_configurations.update(
        use_sim_time=clock,
        color_image_topic="/test/rgb",
        model_checkpoint_path="/tmp/model weights.pt",
    )
    nodes = [
        child
        for entity in description.entities
        for child in (entity.visit(context) or [])
        if isinstance(child, Node)
    ]
    assert len(nodes) == 1


def test_default_parameters_consume_primary_camera_color_images():
    config = yaml.safe_load((PACKAGE / "config" / "sam3.yaml").read_text())
    parameters = config["sam3_segment_by_text"]["ros__parameters"]

    assert parameters["color_image_topic"] == "/cam0/color/image_raw"
    assert parameters["instances_action_name"] == (
        "/lia/cut/perception/sam3_segment_instances_by_text"
    )
    assert parameters["initial_image_timeout_sec"] == 30.0

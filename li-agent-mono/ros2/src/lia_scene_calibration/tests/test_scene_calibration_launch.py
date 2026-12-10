import os
import runpy
from pathlib import Path

import yaml
from launch.actions import DeclareLaunchArgument


os.environ.setdefault("ROS_LOG_DIR", "/tmp/lia_test_ros_logs")
PACKAGE = Path(__file__).resolve().parents[1]
FIXTURES = PACKAGE / "tests/fixtures/synthetic_installation"


def test_launch_requires_selected_parameters_and_external_calibration():
    namespace = runpy.run_path(str(PACKAGE / "launch" / "calibrated_tf.launch.py"))
    description = namespace["generate_launch_description"]()
    arguments = [
        entity.name
        for entity in description.entities
        if isinstance(entity, DeclareLaunchArgument)
    ]

    assert arguments == ["params_file", "calibration_dir"]
    assert all(
        entity.default_value is None
        for entity in description.entities
        if isinstance(entity, DeclareLaunchArgument)
    )


def test_explicit_synthetic_scene_parameters_keep_table_geometry_separate():
    config = yaml.safe_load((FIXTURES / "scene.yaml").read_text())
    parameters = config["lia_scene_tf_publisher"]["ros__parameters"]

    assert parameters["camera_info_topic"] == "/cam0/color/camera_info"
    assert parameters["base_frame"] == "lia_root"
    assert parameters["tabletop_frame"] == "synthetic_level_axes"

    tabletop = config["lia_tabletop_scene_publisher"]["ros__parameters"]
    assert tabletop["base_frame"] == "lia_root"
    assert tabletop["tabletop_frame"] == "synthetic_table"
    assert tabletop["tabletop_center_xyz"] == "0.0 0.0 -0.02"
    assert tabletop["tabletop_frame"] != parameters["tabletop_frame"]


def test_explicit_scene_and_calibration_paths_survive_relocation_and_another_cwd(
    tmp_path, monkeypatch
):
    import shutil
    from launch import LaunchContext
    from launch_ros.utilities import evaluate_parameters
    from launch_ros.actions import Node
    from lia_scene_calibration.calibration import load_calibration

    data = tmp_path / "mounted-test-data"
    shutil.copytree(FIXTURES, data)
    monkeypatch.chdir(tmp_path)
    context = LaunchContext()
    context.launch_configurations.update(
        params_file=str(data / "scene.yaml"),
        calibration_dir=str(data),
    )
    module = runpy.run_path(str(PACKAGE / "launch/calibrated_tf.launch.py"))
    nodes = [
        e
        for e in module["generate_launch_description"]().entities
        if isinstance(e, Node)
    ]
    assert [node.node_executable for node in nodes] == [
        "scene-tf-publisher",
        "tabletop-scene-publisher",
    ]
    tf_parameters = evaluate_parameters(context, nodes[0]._Node__parameters)
    scene_parameters = evaluate_parameters(context, nodes[1]._Node__parameters)
    assert tf_parameters[0] == data / "scene.yaml"
    assert tuple(scene_parameters) == (data / "scene.yaml",)
    calibration = load_calibration(tf_parameters[1]["calibration_dir"])
    assert calibration.camera_to_base_frame == "left_fr3v2_link0"
    assert calibration.tabletop_frame == "synthetic_level_axes"


def test_native_installation_launch_only_starts_shared_robot_tf(tmp_path):
    from launch import LaunchContext
    from launch_ros.actions import Node
    from launch_ros.utilities import evaluate_parameters

    module = runpy.run_path(str(PACKAGE / "launch/installation_tf.launch.py"))
    description = module["generate_launch_description"]()
    arguments = [
        e for e in description.entities if isinstance(e, DeclareLaunchArgument)
    ]
    assert [e.name for e in arguments] == ["robot_config_file", "params_file"]
    assert arguments[0].default_value is None
    context = LaunchContext()
    context.launch_configurations.update(
        robot_config_file=str(tmp_path / "robot.yaml"), params_file=""
    )
    nodes = module["launch_installation"](context)
    assert len(nodes) == 1 and isinstance(nodes[0], Node)
    assert nodes[0].node_executable == "installation-tf-publisher"
    assert evaluate_parameters(context, nodes[0]._Node__parameters) == (
        {"robot_config_file": str(tmp_path / "robot.yaml")},
    )
    context.launch_configurations["params_file"] = str(tmp_path / "tf.yaml")
    params = evaluate_parameters(
        context, module["launch_installation"](context)[0]._Node__parameters
    )
    assert params[0] == tmp_path / "tf.yaml"
    assert params[1] == {"robot_config_file": str(tmp_path / "robot.yaml")}
    context.launch_configurations["robot_config_file"] = "relative.yaml"
    with __import__("pytest").raises(ValueError, match="absolute"):
        module["launch_installation"](context)


def test_ros_distribution_declares_native_calibration_owner():
    import ast

    tree = ast.parse((PACKAGE / "setup.py").read_text())
    setup = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "setup"
    )
    requires = next(k.value for k in setup.keywords if k.arg == "install_requires")
    assert "lia-robots>=0.1.0,<0.2" in ast.literal_eval(requires)

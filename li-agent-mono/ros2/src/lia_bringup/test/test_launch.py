"""Expand the real child launch files without starting ROS nodes or devices."""

from pathlib import Path
import runpy
from unittest.mock import Mock, patch
from ament_index_python.packages import get_package_share_directory

from launch import LaunchContext
from launch.actions import TimerAction
from launch_ros.descriptions import ComposableNode
from launch_ros.utilities import evaluate_parameters
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
import pytest
import yaml


PACKAGE = Path(__file__).resolve().parents[1]
SOURCES = PACKAGE.parent
SCENE_FIXTURES = SOURCES / "lia_scene_calibration/tests/fixtures/synthetic_installation"


def expand(filename, **arguments):
    context = LaunchContext()
    context.launch_configurations.update(arguments)
    nodes = []
    timers = []
    components = []
    current_delay = 0.0

    def component_factory(*args, **kwargs):
        component = ComposableNode(*args, **kwargs)
        components.append(component)
        return component

    def visit(entity):
        if isinstance(entity, TimerAction):
            timers.append(entity)
            return
        if isinstance(entity, Node):
            record = dict(context.launch_configurations)
            record["package"] = entity.node_package
            record["executable"] = entity.node_executable
            record["environment"] = dict(context.environment)
            record["parameters"] = evaluate_parameters(
                context, entity._Node__parameters
            )
            record["arguments"] = entity._Node__arguments
            if components:
                record["effective_parameters"] = evaluate_parameters(
                    context, components[-1].parameters
                )[0]
                record["startup_delay"] = current_delay
            nodes.append(record)
            return
        for child in entity.visit(context) or []:
            visit(child)

    def find_package(package):
        directory = {
            "orbbec_camera": "vendor/orbbec_camera",
            "wuji_hand_driver": "vendor/wuji_hand_driver",
            "franka_description": "vendor/franka_description",
            "franka_hardware": "vendor/franka_ros2/franka_hardware",
        }.get(package, package)
        return str(SOURCES / directory)

    description = runpy.run_path(str(PACKAGE / "launch" / filename))[
        "generate_launch_description"
    ]()

    def available_package(package):
        # This is launch expansion only: resolve physical driver packages from
        # checked-in source without installing or connecting vendor devices.
        source = Path(find_package(package))
        if source.is_dir():
            return str(source)
        return get_package_share_directory(package)

    with (
        patch.object(FindPackageShare, "find", side_effect=find_package),
        patch("launch_ros.descriptions.ComposableNode", side_effect=component_factory),
        patch(
            "ament_index_python.packages.get_package_share_directory",
            side_effect=available_package,
        ),
    ):
        visit(description)
        # Fire timers only after the original launch scopes have been restored.
        for timer in timers:
            current_delay = float(timer.period)
            for action in timer.actions:
                visit(action)
    return sorted(
        nodes, key=lambda node: node.get("camera_name", "")
    ), context.launch_configurations


def test_two_cameras_keep_serials_namespaces_and_arguments_separate():
    nodes, remaining = expand(
        "dual_435le.launch.py",
        cam0_serial_number="00123",
        cam1_serial_number="00456",
    )
    assert [
        (node["camera_name"], node["serial_number"], node["ros_namespace"])
        for node in nodes
    ] == [("cam0", "00123", "/cam0"), ("cam1", "00456", "/cam1")]
    assert all(
        node["effective_parameters"]["depth_registration"] is True
        and node["device_num"] == "2"
        for node in nodes
    )
    assert "camera_name" not in remaining and "ros_namespace" not in remaining


def test_two_cameras_default_to_configured_device_identities():
    nodes, remaining = expand("dual_435le.launch.py")
    assert [
        (node["camera_name"], node["serial_number"], node["ros_namespace"])
        for node in nodes
    ] == [
        ("cam0", "CP4E46300096", "/cam0"),
        ("cam1", "CP4E463000BA", "/cam1"),
    ]
    params = [node["effective_parameters"] for node in nodes]
    assert all(
        p["color_width"] == 1280
        and p["color_height"] == 800
        and p["color_fps"] == 0
        and p["depth_width"] == 0
        and p["depth_height"] == 0
        and p["depth_fps"] == 0
        for p in params
    )
    assert [(p["sync_mode"], p["trigger_out_enabled"]) for p in params] == [
        ("primary", True),
        ("secondary_synced", False),
    ]
    assert [node["startup_delay"] for node in nodes] == [2.0, 0.0]
    import yaml

    for node, filename in zip(
        nodes, ("camera_params.yaml", "camera_secondary_params.yaml")
    ):
        expected = yaml.safe_load((PACKAGE / "config" / filename).read_text())
        # The vendor node has no depth-undistortion parameter implementation.
        expected.pop("enable_depth_undistortion")
        actual = node["effective_parameters"]
        assert {key: actual[key] for key in expected} == expected

    assert all(
        p["enable_color_auto_exposure"] is True
        and p["color_exposure"] == 30
        and p["color_gain"] == 16
        and p["depth_registration"] is True
        and p["align_mode"] == "HW"
        and p["enable_laser"] is False
        and p["enable_ldp"] is False
        and p["enable_colored_point_cloud"] is True
        and p["time_domain"] == "global"
        and p["enable_sync_host_time"] is True
        for p in params
    )
    assert all(
        node["usb_port"] == ""
        and node["enumerate_net_device"] == "true"
        and node["net_device_ip"] == ""
        and node["net_device_port"] == "0"
        for node in nodes
    )
    assert all(
        node["environment"][key] == "1"
        for node in nodes
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    )
    assert "camera_name" not in remaining and "ros_namespace" not in remaining


def test_camera_config_override_and_single_camera_cli_override(tmp_path):
    config = tmp_path / "cameras.yaml"
    config.write_text(
        "camera_bringup:\n  cam0_serial_number: '00123'\n  cam1_serial_number: '00456'\n"
    )
    nodes, _ = expand(
        "dual_435le.launch.py", config=str(config), cam0_serial_number="00999"
    )
    assert [node["serial_number"] for node in nodes] == ["00999", "00456"]


def test_camera_parameter_files_are_independent_and_override_driver_defaults(tmp_path):
    params_file = tmp_path / "primary.yaml"
    params_file.write_text(
        "color_width: 800\ncolor_height: 600\ncolor_fps: 5\ncolor_gain: 20\n"
    )
    nodes, remaining = expand("dual_435le.launch.py", cam0_params_file=str(params_file))
    primary, secondary = [node["effective_parameters"] for node in nodes]
    assert (
        primary["color_width"],
        primary["color_height"],
        primary["color_fps"],
        primary["color_gain"],
    ) == (800, 600, 5, 20)
    assert (
        secondary["color_width"],
        secondary["color_height"],
        secondary["color_fps"],
        secondary["color_gain"],
    ) == (1280, 800, 0, 16)
    assert "config_file_path" not in remaining


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        "camera_bringup: []",
        "camera_bringup: {}",
        "camera_bringup: {cam0_serial_number: 123, cam1_serial_number: '00456'}",
        "camera_bringup: {cam0_serial_number: '00123', cam1_serial_number: '00123'}",
        "camera_bringup: {cam0_usb_port: '2-1.1', cam1_usb_port: '2-1.1'}",
    ],
)
def test_camera_config_rejects_missing_invalid_or_duplicate_selectors(
    tmp_path, content
):
    config = tmp_path / "cameras.yaml"
    config.write_text(content)
    with pytest.raises(ValueError):
        expand("dual_435le.launch.py", config=str(config))


def test_two_cameras_select_distinct_usb_ports_without_serials():
    nodes, remaining = expand(
        "dual_435le.launch.py",
        cam0_usb_port="2-1.1",
        cam1_usb_port="2-1.2",
    )
    assert [
        (
            node["camera_name"],
            node["usb_port"],
            node["serial_number"],
            node["ros_namespace"],
        )
        for node in nodes
    ] == [("cam0", "2-1.1", "", "/cam0"), ("cam1", "2-1.2", "", "/cam1")]
    assert all(
        node["device_num"] == "2" and node["effective_parameters"]["color_fps"] == 0
        for node in nodes
    )
    assert "usb_port" not in remaining and "serial_number" not in remaining


@pytest.mark.parametrize(
    "arguments",
    [
        {"cam0_usb_port": "2-1.1", "cam1_usb_port": "2-1.1"},
        {
            "cam0_usb_port": "2-1.1",
            "cam0_serial_number": "00123",
            "cam1_usb_port": "2-1.2",
        },
    ],
)
def test_camera_cli_selection_rejects_duplicate_or_ambiguous_devices(arguments):
    with pytest.raises(ValueError):
        expand("dual_435le.launch.py", **arguments)


def test_perception_uses_independent_default_and_overridden_parameter_files(
    monkeypatch,
):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(key, "8")
    scene_file = SCENE_FIXTURES / "scene.yaml"
    calibration = SCENE_FIXTURES
    selection = {
        "calibration_params_file": str(scene_file),
        "calibration_dir": str(calibration),
    }
    nodes, remaining = expand("perception.launch.py", **selection)
    files = [Path(node["params_file"]) for node in nodes]
    assert [file.name for file in files] == [
        "sam3.yaml",
        "simple_pose_estimation.yaml",
        "scene.yaml",
        "scene.yaml",
    ]
    assert all(file.is_file() for file in files)
    assert "params_file" not in remaining

    nodes, remaining = expand(
        "perception.launch.py", sam3_params_file="/tmp/sam3-custom.yaml", **selection
    )
    assert nodes[0]["params_file"] == "/tmp/sam3-custom.yaml"
    assert [Path(node["params_file"]) for node in nodes[1:]] == files[1:]
    assert "params_file" not in remaining

    assert all(node["calibration_dir"] == str(calibration) for node in nodes[2:])
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert [node["environment"][key] for node in nodes] == ["8", "8", "1", "1"]


def test_perception_requires_explicit_scene_selection():
    with pytest.raises(RuntimeError, match="calibration_dir"):
        expand("perception.launch.py")


def test_hands_launch_uses_existing_driver_processes_and_parameters():
    from launch.actions import ExecuteProcess
    from launch_ros.utilities import evaluate_parameters, normalize_parameters

    context = LaunchContext()
    context.launch_configurations.update(
        sharpa_serial="00123", sharpa_speed="0.2", sharpa_current="0.4", g20_can="can1"
    )
    module = runpy.run_path(str(PACKAGE / "launch/hands.launch.py"))
    with patch.dict(module["launch_hands"].__globals__, Node=Mock(wraps=Node)):
        factory = module["launch_hands"].__globals__["Node"]
        nodes = module["launch_hands"](context)
        parameters = [call.kwargs["parameters"] for call in factory.call_args_list]
    assert len(nodes) == 2 and all(isinstance(node, ExecuteProcess) for node in nodes)
    assert [(node.node_package, node.node_executable) for node in nodes] == [
        ("sharpa_driver", "sharpa_driver"),
        ("linker_hand_ros2_sdk", "linker_hand_sdk"),
    ]
    params = [
        evaluate_parameters(context, normalize_parameters(value))[0]
        for value in parameters
    ]
    assert params[0]["serial"] == "00123" and params[0]["hand_side"] == "left"
    assert (
        params[0]["speed_coefficient"] == 0.2
        and params[0]["current_coefficient"] == 0.4
    )
    assert params[1] == dict(
        hand_type="right", hand_joint="G20", is_touch=False, can="can1"
    )
    with pytest.raises(ValueError, match="sharpa_serial"):
        expand("hands.launch.py")
    with pytest.raises(ValueError, match="sharpa_serial"):
        expand("hands.launch.py", sharpa_serial=" ")


@pytest.fixture
def wuji_station(monkeypatch):
    for key, value in {
        "FRANKA_LEFT_DEVICE_ID": "192.0.2.11",
        "FRANKA_RIGHT_DEVICE_ID": "192.0.2.12",
        "WUJI_LEFT_SERIAL": "test-left-wuji",
        "WUJI_RIGHT_SERIAL": "test-right-wuji",
    }.items():
        monkeypatch.setenv(key, value)
    return PACKAGE.parents[2] / "data/robots/franka_wuji.real.yaml"


def test_fr3_wuji_composes_real_drivers_and_three_camera_models(wuji_station):
    nodes, remaining = expand("fr3_wuji.launch.py", robot_config=str(wuji_station))
    managers = [n for n in nodes if n["executable"] == "ros2_control_node"]
    assert len(managers) == 2
    assert all(n["use_fake_hardware"] == "false" for n in managers)
    assert all(n["supervised"] == "true" for n in managers)
    assert all(n["robot_ips"] == "['192.0.2.11', '192.0.2.12']" for n in managers)
    assert not any(n["package"] == "moveit_ros_move_group" for n in nodes)
    hands = [n for n in nodes if n["package"] == "wuji_hand_driver"]
    assert len(hands) == 2
    assert [n["parameters"][-1] for n in hands] == [
        {"hand_side": "left", "serial": "test-left-wuji"},
        {"hand_side": "right", "serial": "test-right-wuji"},
    ]
    cameras = [n for n in nodes if "camera_name" in n]
    assert [
        (n["camera_name"], n["serial_number"], n["ros_namespace"]) for n in cameras
    ] == [
        ("cam0", "CP4N5630008Z", "/cam0"),
        ("cam1", "CV275610008G", "/cam1"),
        ("cam2", "CV2T661000EV", "/cam2"),
    ]
    params = [n["effective_parameters"] for n in cameras]
    assert [(p["color_width"], p["color_height"]) for p in params] == [
        (1280, 800),
        (640, 480),
        (640, 480),
    ]
    assert [p["enable_depth"] for p in params] == [True, False, False]
    assert params[0]["depth_registration"] is True and params[0]["align_mode"] == "HW"
    assert params[1]["color_format"] == params[2]["color_format"] == "ANY"
    assert params[1]["color_fps"] == params[2]["color_fps"] == 0
    assert (
        params[0]["color_fps"],
        params[0]["color_format"],
        params[0]["depth_fps"],
        params[0]["depth_format"],
    ) == (10, "MJPG", 10, "Y16")
    assert (params[0]["depth_width"], params[0]["depth_height"]) == (1280, 800)
    assert params[0]["device_preset"] == "AMR Perception"
    assert params[0]["enumerate_net_device"] is True
    assert [n["startup_delay"] for n in cameras] == [0.0, 6.0, 9.0]
    assert all(
        p["time_domain"] == "global" and p["enable_sync_host_time"] for p in params
    )
    assert all(p["device_num"] == 3 and p["sync_mode"] == "standalone" for p in params)
    assert "camera_name" not in remaining and "left_serial" not in remaining


@pytest.mark.parametrize("station", ["fr3_wuji", "fr3_mix"])
def test_station_registers_exit_supervision(wuji_station, station):
    from launch.actions import RegisterEventHandler
    from launch.events import Shutdown
    from launch.events.process import ProcessExited

    context = LaunchContext()
    config = (
        wuji_station
        if station == "fr3_wuji"
        else PACKAGE.parents[2] / "data/robots/franka_lsharpa_rg20.real.yaml"
    )
    context.launch_configurations["robot_config"] = str(config)
    compose = runpy.run_path(str(PACKAGE / "launch" / (station + ".launch.py")))[
        "compose"
    ]
    actions = compose(context)
    registration = next(a for a in actions if isinstance(a, RegisterEventHandler))
    registration.execute(context)
    event = ProcessExited(
        action=Node(package="controller_manager", executable="spawner"),
        name="initializer",
        cmd=["/ros/spawner"],
        cwd=None,
        env=None,
        pid=123,
        returncode=0,
    )
    assert context.would_handle_event(event)
    assert registration.event_handler.handle(event, context) == []
    event = ProcessExited(
        action=Node(package="driver", executable="hardware"),
        name="driver",
        cmd=["/ros/driver"],
        cwd=None,
        env=None,
        pid=124,
        returncode=0,
    )
    assert isinstance(
        registration.event_handler.handle(event, context)[0].event, Shutdown
    )


def test_fr3_mix_preserves_driver_selection_and_camera_sync():
    path = PACKAGE.parents[2] / "data/robots/franka_lsharpa_rg20.real.yaml"
    nodes, _ = expand("fr3_mix.launch.py", robot_config=str(path))
    managers = [n for n in nodes if n["executable"] == "ros2_control_node"]
    assert len(managers) == 2
    assert all(n["robot_ips"] == "['172.16.26.3', '172.16.26.2']" for n in managers)
    assert all(n["use_fake_hardware"] == "false" for n in managers)
    assert len([n for n in nodes if n["package"] == "sharpa_driver"]) == 1
    assert len([n for n in nodes if n["package"] == "linker_hand_ros2_sdk"]) == 1
    assert not any(n["package"] == "wuji_hand_driver" for n in nodes)
    cameras = [n for n in nodes if "camera_name" in n]
    assert [n["serial_number"] for n in cameras] == ["CP4E46300096", "CP4E463000BA"]
    assert [n["effective_parameters"]["sync_mode"] for n in cameras] == [
        "primary",
        "secondary_synced",
    ]


@pytest.mark.parametrize(
    "station,robot", [("fr3_mix", "franka_lsharpa_rg20"), ("fr3_wuji", "franka_wuji")]
)
def test_machine_launch_rejects_simulation_config(station, robot):
    path = PACKAGE.parents[2] / f"data/robots/{robot}.isaac.yaml"
    with pytest.raises(ValueError, match="physical devices"):
        expand(station + ".launch.py", robot_config=str(path))


def test_fr3_wuji_reads_device_identity_from_selected_instance(wuji_station, tmp_path):
    config = yaml.safe_load(wuji_station.read_text())
    config["device_ids"]["cam1"] = "replacement-left-camera"
    config["cameras"]["cam1"].update(width=640, height=400)
    path = tmp_path / "wuji.yaml"
    path.write_text(yaml.safe_dump(config))
    nodes, _ = expand("fr3_wuji.launch.py", robot_config=str(path))
    left = next(n for n in nodes if n.get("camera_name") == "cam1")
    assert left["effective_parameters"]["serial_number"] == "replacement-left-camera"
    assert left["effective_parameters"]["color_width"] == 640
    assert left["effective_parameters"]["color_height"] == 400

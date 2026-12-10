from pathlib import Path
import runpy
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, LogInfo, TimerAction
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
import pytest
import xacro
import yaml


PACKAGE = Path(__file__).resolve().parents[1]
CONFIG = PACKAGE / "config/expo_ft.yaml"
LAUNCH = PACKAGE / "launch/expo_ft.launch.py"


def compose(monkeypatch, **overrides):
    module = runpy.run_path(str(LAUNCH))
    context = LaunchContext()
    for action in module["generate_launch_description"]().entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    context.launch_configurations["station_config"] = str(CONFIG)
    context.launch_configurations.update(overrides)
    calls = []

    def include(package, filename, **arguments):
        calls.append((package, filename, arguments))
        return LogInfo(msg=package)

    monkeypatch.setitem(module["compose"].__globals__, "include", include)
    actions = module["compose"](context)
    return calls, actions, context


def test_station_preserves_device_identities_and_hand_mode(monkeypatch):
    calls, actions, _ = compose(monkeypatch, start_hands="true")
    arms, hands = calls[:2]
    assert arms[0] == "lia_moveit"
    assert arms[2]["robot_ips"] == "['172.16.0.3', '172.16.0.2']"
    assert arms[2]["active_arms"] == "left"
    assert arms[2]["start_move_group"] is False
    assert hands[:2] == ("linker_hand_o30i_ros2_sdk", "dual_linker_hand_o30i.launch.py")
    assert hands[2] == {
        "read_only": True,
        "left_canfd_device": 1,
        "right_canfd_device": 0,
        "left_channel": "0",
        "right_channel": "0",
    }
    timers = [a for a in actions if hasattr(a, "period")]
    assert [float(a.period) for a in timers] == [0.0, 6.0, 12.0]
    cameras = calls[2:]
    assert [c[2]["camera_name"] for c in cameras] == ["cam0", "cam1", "cam2"]
    assert cameras[0][2]["net_device_ip"] == "192.168.1.10"
    assert cameras[1][2]["serial_number"] == "CV2C8610014C"
    assert cameras[2][2]["serial_number"] == "CV2C8610010J"
    assert all(c[2]["time_domain"] == "global" for c in cameras)


def test_component_switches_can_omit_physical_drivers(monkeypatch):
    calls, actions, _ = compose(
        monkeypatch, start_arms="false", start_hands="false", start_cameras="false"
    )
    assert calls == []
    assert len(actions) == 1


def test_calibrated_mounts_reach_robot_description():
    station = yaml.safe_load(CONFIG.read_text())
    path = Path(get_package_share_directory("lia_robot_description"))
    robot = ET.fromstring(
        xacro.process_file(
            str(path / "robots/lia_dual_fr3/lia_dual_fr3.urdf.xacro"),
            mappings=station["mounts"],
        ).toxml()
    )
    for side in ("left", "right"):
        joint = robot.find(f"joint[@name='dual_arm_45_base_link_to_{side}_base']")
        for kind in ("xyz", "rpy"):
            assert (
                joint.find("origin").get(kind)
                == station["mounts"][f"{side}_mount_{kind}"]
            )


def test_mount_launch_arguments_reach_published_description():
    source = PACKAGE.parent / "lia_moveit/launch/moveit.launch.py"
    module = runpy.run_path(str(source))
    context = LaunchContext()
    for action in module["generate_launch_description"]().entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    context.launch_configurations.update(
        use_rviz="false", external_joint_states="true", right_mount_xyz="0.1 0.2 0.3"
    )
    nodes = module["generate_robot_nodes"](context)
    rsp = next(
        n for n in nodes if getattr(n, "node_package", None) == "robot_state_publisher"
    )
    parameters = evaluate_parameters(context, rsp._Node__parameters)
    xml = next(
        p["robot_description"]
        for p in parameters
        if isinstance(p, dict) and "robot_description" in p
    )
    joint = ET.fromstring(xml).find(
        "joint[@name='dual_arm_45_base_link_to_right_base']"
    )
    assert joint.find("origin").get("xyz") == "0.1 0.2 0.3"
    context.launch_configurations["right_mount_xyz"] = "nan 0 0"
    with pytest.raises(ValueError, match="right_mount_xyz"):
        module["generate_robot_nodes"](context)


@pytest.mark.parametrize(
    "active_arms,sides", [(None, ("left",)), ("both", ("left", "right"))]
)
@pytest.mark.parametrize("start_hands", [None, "true"])
def test_installed_station_expands_selected_drivers_without_starting_processes(
    active_arms,
    sides,
    start_hands,
):
    module = runpy.run_path(str(LAUNCH))
    context = LaunchContext()
    if active_arms is not None:
        context.launch_configurations["active_arms"] = active_arms
    if start_hands is not None:
        context.launch_configurations["start_hands"] = start_hands
    nodes = []
    delays = []
    camera_profiles = []
    original_profile = context.environment.get("FASTRTPS_DEFAULT_PROFILES_FILE")

    def visit(entity):
        if isinstance(entity, Node):
            entity._perform_substitutions(context)
            if entity.node_executable == "component_container":
                camera_profiles.append(
                    context.environment["FASTRTPS_DEFAULT_PROFILES_FILE"]
                )
            nodes.append(
                (entity, evaluate_parameters(context, entity._Node__parameters))
            )
            return
        if isinstance(entity, TimerAction):
            delays.append(float(entity.period))
            for action in entity.actions:
                visit(action)
            return
        for child in entity.visit(context) or []:
            visit(child)

    visit(module["generate_launch_description"]())
    managers = [(n, p) for n, p in nodes if n.node_executable == "ros2_control_node"]
    assert len(managers) == len(sides)
    for side, (manager, parameters) in zip(sides, managers, strict=True):
        assert manager.expanded_node_namespace == f"/{side}"
        xml = next(
            p["robot_description"]
            for p in parameters
            if isinstance(p, dict) and "robot_description" in p
        )
        system = ET.fromstring(xml).find("ros2_control")
        assert (
            system.findtext("hardware/plugin")
            == "franka_hardware/FrankaHardwareInterface"
        )
        assert (
            system.findtext("hardware/param[@name='robot_ip']")
            == {
                "left": "172.16.0.3",
                "right": "172.16.0.2",
            }[side]
        )
    publishers = [p for n, p in nodes if n.node_package == "joint_state_publisher"]
    assert len(publishers) == 1
    assert list(publishers[0][0]["source_list"]) == [
        f"/{side}/franka/joint_states" for side in sides
    ]
    hands = [p[0] for n, p in nodes if n.node_package == "linker_hand_o30i_ros2_sdk"]
    if start_hands == "true":
        assert len(hands) == 2
        assert all(p["read_only"] and not p["move_on_startup"] for p in hands)
        assert [p["canfd_device"] for p in hands] == [1, 0]
    else:
        assert hands == []
    containers = [n for n, _ in nodes if n.node_executable == "component_container"]
    assert len(containers) == 3
    assert [n.expanded_node_namespace for n in containers] == [
        "/cam0",
        "/cam1",
        "/cam2",
    ]
    assert delays == [0.0, 6.0, 12.0]
    assert len(camera_profiles) == 3
    assert len(set(camera_profiles)) == 1
    profile = ET.parse(camera_profiles[0])
    ns = {"dds": "http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles"}
    shm = profile.find(
        "dds:transport_descriptors/dds:transport_descriptor[dds:type='SHM']", ns
    )
    assert int(shm.findtext("dds:segment_size", namespaces=ns)) == 128 * 1024 * 1024
    assert context.environment.get("FASTRTPS_DEFAULT_PROFILES_FILE") == original_profile

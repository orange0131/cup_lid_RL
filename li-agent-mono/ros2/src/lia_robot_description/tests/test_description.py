from pathlib import Path
import math
import xml.etree.ElementTree as ET
import subprocess
import runpy
import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from ament_index_python.packages import get_package_share_directory

import xacro


PACKAGE = Path(__file__).resolve().parents[1]
ROBOT = PACKAGE / "robots" / "lia_dual_fr3"


@pytest.mark.parametrize(
    "model, joints",
    [
        ("lia_dual_fr3", 14),
        ("lia_dual_fr3_sharpa", 58),
        ("lia_dual_fr3_wuji", 54),
    ],
)
def test_models_preserve_arm_geometry_and_resolve_semantics_and_meshes(
    model, joints, tmp_path
):
    def expand(name, suffix):
        return ET.fromstring(
            xacro.process_file(
                str(PACKAGE / "robots" / name / f"{name}.{suffix}.xacro")
            ).toxml()
        )

    robot = expand(model, "urdf")
    bare = expand("lia_dual_fr3", "urdf")
    for element in bare:
        matching = robot.find(f"{element.tag}[@name='{element.get('name')}']")
        assert matching is not None
        assert ET.canonicalize(
            ET.tostring(element, encoding="unicode"), strip_text=True
        ) == ET.canonicalize(ET.tostring(matching, encoding="unicode"), strip_text=True)
    assert sum(j.get("type") == "revolute" for j in robot.findall("joint")) == joints
    links = {e.get("name") for e in robot.findall("link")}
    joint_names = {e.get("name") for e in robot.findall("joint")}
    assert len(links) == len(robot.findall("link"))
    assert len(joint_names) == len(robot.findall("joint"))
    for mesh in robot.iter("mesh"):
        package, relative = (
            mesh.get("filename").removeprefix("package://").split("/", 1)
        )
        assert (Path(get_package_share_directory(package)) / relative).is_file()
    srdf = expand(model, "srdf")
    assert srdf.get("name") == robot.get("name")
    for group in srdf.findall("group"):
        for joint in group.findall("joint"):
            assert joint.get("name") in joint_names
        for chain in group.findall("chain"):
            assert {chain.get("base_link"), chain.get("tip_link")} <= links
    for pair in srdf.findall("disable_collisions"):
        assert {pair.get("link1"), pair.get("link2")} <= links
    path = tmp_path / "robot.urdf"
    path.write_text(ET.tostring(robot, encoding="unicode"))
    subprocess.run(["check_urdf", str(path)], check=True, capture_output=True)


def test_launch_defaults_to_bare_model_and_rejects_double_hand_selection():
    module = runpy.run_path(str(PACKAGE / "launch/description.launch.py"))
    context = LaunchContext()
    for action in module["generate_launch_description"]().entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    assert context.launch_configurations["robot_model"] == "lia_dual_fr3"
    context.launch_configurations.update(robot_model="lia_dual_fr3_sharpa", hand="true")
    with pytest.raises(ValueError, match="Franka gripper"):
        module["launch_setup"](context)


def test_dual_arm_control_description_exports_joint_and_wrench_interfaces():
    doc = ET.fromstring(
        xacro.process_file(
            str(ROBOT / "lia_dual_fr3.urdf.xacro"),
            mappings={"ros2_control": "true", "use_fake_hardware": "true"},
        ).toxml()
    )
    systems = doc.findall("ros2_control")
    assert len(systems) == 2
    for prefix, system in zip(("left", "right"), systems):
        assert system.findtext("hardware/plugin") == "mock_components/GenericSystem"
        assert [joint.attrib["name"] for joint in system.findall("joint")] == [
            f"{prefix}_fr3v2_joint{i}" for i in range(1, 8)
        ]
        sensor = system.find("sensor")
        assert sensor.attrib["name"] == f"{prefix}_fr3v2_tcp"
        assert [item.attrib["name"] for item in sensor] == [
            "force.x",
            "force.y",
            "force.z",
            "torque.x",
            "torque.y",
            "torque.z",
        ]
    names = [link.attrib["name"] for link in doc.findall("link")]
    assert len(set(names)) == len(names)


def test_real_single_arm_xacro_has_matching_names_without_connecting_hardware():
    doc = ET.fromstring(
        xacro.process_file(
            str(PACKAGE / "ros2_control/single_fr3.urdf.xacro"),
            mappings={"arm_prefix": "left", "robot_type": "fr3v2"},
        ).toxml()
    )
    system = doc.find("ros2_control")
    assert (
        system.findtext("hardware/plugin") == "franka_hardware/FrankaHardwareInterface"
    )
    assert system.find("joint").attrib["name"] == "left_fr3v2_joint1"
    assert system.find("sensor").attrib["name"] == "left_fr3v2_tcp"


def test_semantic_root_places_left_mount_on_positive_y():
    # Reference: LitChiMimic lychee_dual_fr3_dual_sharpa_semantic asset,
    # installation.semantic_root_joint (source reference in README).
    doc = ET.fromstring(
        xacro.process_file(str(ROBOT / "lia_dual_fr3.urdf.xacro")).toxml()
    )
    root_joint = doc.find("joint[@name='lia_root_to_dual_arm_45_base_link']")
    origin = root_joint.find("origin")
    assert root_joint.find("parent").attrib["link"] == "lia_root"
    assert [float(value) for value in origin.attrib["xyz"].split()] == [0.0, 0.0, 0.0]
    roll, pitch, yaw = map(float, origin.attrib["rpy"].split())
    assert roll == pitch == 0.0
    assert math.isclose(yaw, math.pi, abs_tol=1e-12)
    for side, expected_y in (("left", 0.18), ("right", -0.18)):
        mount = doc.find(f"joint[@name='dual_arm_45_base_link_to_{side}_base']/origin")
        x, y, z = map(float, mount.attrib["xyz"].split())
        root_x = math.cos(yaw) * x - math.sin(yaw) * y
        root_y = math.sin(yaw) * x + math.cos(yaw) * y
        assert math.isclose(root_x, 0.038, abs_tol=1e-12)
        assert math.isclose(root_y, expected_y, abs_tol=1e-12)
        assert z == 0.304

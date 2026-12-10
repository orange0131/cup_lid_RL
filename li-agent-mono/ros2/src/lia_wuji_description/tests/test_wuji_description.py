"""Validate official source fidelity, installed meshes and composable hand trees."""

from copy import deepcopy
import json
from pathlib import Path
import struct
import subprocess
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import pytest
import xacro

PACKAGE = Path(__file__).resolve().parents[1]
BRAND = PACKAGE.name.removeprefix("lia_").removesuffix("_description")
UPSTREAM = PACKAGE.parent / "vendor" / f"{BRAND}_description"
SOURCE = json.loads((UPSTREAM / "SOURCE.json").read_text())


def clean(element):
    element.text = (element.text or "").strip() or None
    element.tail = None
    for child in element:
        clean(child)
    return ET.canonicalize(ET.tostring(element, encoding="unicode"))


@pytest.mark.parametrize("side", ["left", "right"])
def test_official_geometry_limits_and_installed_meshes(side, tmp_path):
    share = Path(get_package_share_directory(PACKAGE.name))
    xml = xacro.process_file(
        str(share / "urdf/hand.urdf.xacro"),
        mappings={"side": side, "prefix": "robot_a_"},
    ).toxml()
    output = tmp_path / "hand.urdf"
    output.write_text(xml)
    subprocess.run(
        ["check_urdf", str(output)], check=True, capture_output=True, text=True
    )
    actual = ET.fromstring(xml)
    source = ET.parse(UPSTREAM / SOURCE["urdf"][side]).getroot()
    expected = [deepcopy(e) for e in source if e.tag != "mujoco"]
    for element in expected:
        for e in element.iter():
            if e.tag in ("link", "joint") and "name" in e.attrib:
                e.set("name", "robot_a_" + e.get("name"))
            if e.tag in ("parent", "child"):
                e.set("link", "robot_a_" + e.get("link"))
            if e.tag == "mesh":
                relative = e.get("filename").split("/meshes/", 1)[1]
                if BRAND == "sharpa":
                    relative = f"{side}/{relative}"
                e.set("filename", f"package://{PACKAGE.name}/meshes/{relative}")
    assert [clean(e) for e in actual] == [clean(e) for e in expected]
    assert sum(j.get("type") == "revolute" for j in actual.findall("joint")) == (
        22 if BRAND == "sharpa" else 20
    )
    for filename in {m.get("filename") for m in actual.iter("mesh")}:
        mesh = share / filename.removeprefix(f"package://{PACKAGE.name}/")
        data = mesh.read_bytes()
        relative = filename.split("/meshes/", 1)[1]
        original = (
            UPSTREAM
            / f"wave_01/{side}_sharpa_wave/meshes"
            / Path(relative).relative_to(side)
            if BRAND == "sharpa"
            else UPSTREAM / "hand2/hand2_beta2/body/meshes" / relative
        )
        assert data == original.read_bytes(), mesh
        assert len(data) > 84
        # All selected official assets are binary STL; reject LFS pointers/truncated files.
        triangles = struct.unpack_from("<I", data, 80)[0]
        assert triangles > 0 and len(data) == 84 + 50 * triangles, mesh


def test_two_instances_can_share_one_robot_without_name_collisions(tmp_path):
    share = Path(get_package_share_directory(PACKAGE.name))
    # Repeat the same hand to exercise prefixing, even when upstream left/right names differ.
    root_name = "left_hand_C_MC" if BRAND == "sharpa" else "l_wrist"
    path = tmp_path / "pair.xacro"
    path.write_text(f'''<robot name="pair" xmlns:xacro="http://www.ros.org/wiki/xacro">
      <xacro:include filename="{share}/urdf/left.xacro"/>
      <link name="test_world"/>
      <xacro:{BRAND}_left_hand prefix="a_"/>
      <xacro:{BRAND}_left_hand prefix="b_"/>
      <joint name="test_mount_a" type="fixed"><parent link="test_world"/><child link="a_{root_name}"/></joint>
      <joint name="test_mount_b" type="fixed"><parent link="test_world"/><child link="b_{root_name}"/></joint>
    </robot>''')
    xml = xacro.process_file(str(path)).toxml()
    robot = ET.fromstring(xml)
    for tag in ("link", "joint"):
        names = [e.get("name") for e in robot.findall(tag)]
        assert len(names) == len(set(names))
    path = tmp_path / "pair.urdf"
    path.write_text(xml)
    subprocess.run(
        ["check_urdf", str(path)], check=True, capture_output=True, text=True
    )

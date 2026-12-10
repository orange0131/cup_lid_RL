"""Verify installed full-model provenance, collision geometry and calibrated transforms."""

import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lia_moveit_isaac import configuration, scene


@pytest.fixture
def deployment():
    params, metadata = configuration.load_configuration()
    sim_path = (
        Path(get_package_share_directory("lia_moveit_isaac"))
        / "lia_sim/conf/franka_lsharpa_rg20.json"
    )
    return SimpleNamespace(
        _params=params,
        metadata=metadata,
        sim_path=sim_path,
        sim_data=json.loads(sim_path.read_text()),
    )


def test_canonical_full_model_retains_geometry_mimics_and_root_rotation(deployment):
    model = ET.fromstring(deployment._params["robot_description"])
    source = ET.parse(
        deployment.sim_path.parent / deployment.sim_data["robot_urdf"]
    ).getroot()
    assert len(model.findall("link")) == len(source.findall("link"))
    assert len(model.findall(".//collision")) == len(source.findall(".//collision"))
    movable = [j for j in model.findall("joint") if j.get("type") != "fixed"]
    assert len(movable) == 57
    assert len([j for j in movable if j.find("mimic") is None]) == 52
    assert "lychee_root" not in deployment._params["robot_description"]
    joint = model.find("joint[@name='lia_root_to_dual_arm_45_base_link']")
    assert float(joint.find("origin").get("rpy").split()[2]) == pytest.approx(np.pi)
    for mesh in model.findall(".//mesh"):
        assert mesh.get("filename").startswith("file:///")
    for link in source.findall("link"):
        name = link.get("name").replace("lychee_root", "lia_root")
        assert len(model.find(f"link[@name='{name}']").findall("collision")) == len(
            link.findall("collision")
        )


def test_semantics_only_add_topological_hand_exclusions(deployment):
    model = ET.fromstring(deployment._params["robot_description"])
    semantic = ET.fromstring(deployment._params["robot_description_semantic"])
    assert semantic.get("name") == model.get("name")
    assert {g.get("name") for g in semantic.findall("group")} == {
        "left_arm",
        "right_arm",
        "both_arms",
    }
    exclusions = {
        frozenset((e.get("link1"), e.get("link2")))
        for e in semantic.findall("disable_collisions")
    }
    # Independent geometry is retained; direct hand neighbors are excluded.
    for joint in model.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        if (
            model.find(f"link[@name='{parent}']/collision") is not None
            and model.find(f"link[@name='{child}']/collision") is not None
        ):
            assert frozenset((parent, child)) in exclusions
    left = next(
        l.get("name")
        for l in model.findall("link")
        if l.get("name").startswith("left_") and "thumb" in l.get("name")
    )
    right = next(
        l.get("name")
        for l in model.findall("link")
        if l.get("name").startswith("right_g20_") and "thumb" in l.get("name")
    )
    assert frozenset((left, right)) not in exclusions


def test_table_uses_actual_top_and_four_legs_in_world(deployment):
    table = deployment.metadata["table"]
    assert table["frame_id"] == "world"
    top, *legs = table["primitives"]
    assert top["dimensions"] == pytest.approx([0.8, 1.2, 0.03214285714285714])
    assert top["position"] == pytest.approx([0.29, 0.0, -0.01607142857142857])
    assert top["position"][2] + top["dimensions"][2] / 2 == 0
    assert len(legs) == 4
    assert {(round(p["position"][0], 2), p["position"][1]) for p in legs} == {
        (0.61, 0.48),
        (0.61, -0.48),
        (-0.03, 0.48),
        (-0.03, -0.48),
    }
    assert all(
        p["dimensions"] == pytest.approx([0.7178571428571429, 0.023]) for p in legs
    )
    assert deployment.metadata["coverage"]["excluded"] == [
        "lemon",
        "knife",
        "attached objects",
        "contact/grasp validity",
    ]


def test_camera_alias_and_tabletop_match_calibration_without_duplicate_isaac_frame(
    deployment,
):
    calibration = json.loads(
        (deployment.sim_path.parent / "cam0_extrinsics.json").read_text()
    )
    transforms = deployment.metadata["static_transforms"]
    assert [t["child"] for t in transforms] == [
        "lia_root",
        "camera_color_optical_frame",
        "lemon_tabletop",
    ]
    camera = transforms[1]
    assert camera["parent"] == calibration["camera_to_base"]["parent_frame"]
    np.testing.assert_allclose(
        camera["xyz"], calibration["camera_to_base"]["translation"]
    )
    np.testing.assert_allclose(
        Rotation.from_quat(camera["xyzw"]).as_matrix(),
        Rotation.from_quat(
            calibration["camera_to_base"]["quaternion_xyzw"]
        ).as_matrix(),
    )
    tabletop = transforms[2]
    rotation = Rotation.from_quat(tabletop["xyzw"]).as_matrix()
    gravity = np.array(calibration["gravity_down_camera"])
    np.testing.assert_allclose(
        rotation[:, 2], -gravity / np.linalg.norm(gravity), atol=1e-14
    )
    assert tabletop["xyz"] == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-14)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_table_readback_compares_geometry_after_equivalent_object_reframing(deployment):
    from copy import deepcopy

    expected = scene.table_scene(deployment.metadata["table"]).world.collision_objects[
        0
    ]
    actual = deepcopy(expected)
    actual.header.frame_id = "lia_root"
    actual.pose.position.z = 0.123
    for pose in actual.primitive_poses:
        pose.position.z -= 0.123
    assert scene.same_table(actual, expected)
    actual.primitive_poses[0].position.z += 0.001
    assert not scene.same_table(actual, expected)

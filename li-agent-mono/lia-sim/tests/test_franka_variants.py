from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from lia_sim.robots import create_robot_backend, load_device_protocol, robot_module
from lia_sim.robots.franka_sharpa.assets import load_model as sharpa_model
from lia_sim.robots.franka_wuji.assets import load_model as wuji_model
from lia_sim.robots.dual_franka.protocol import controller_config


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "name,loader,count",
    [("franka_sharpa", sharpa_model, 58), ("franka_wuji", wuji_model, 54)],
)
def test_fixed_sim_models_preserve_base_and_both_franka_arms(
    name, loader, count, tmp_path
):
    model = loader()
    assert len(model["joints"]) == count
    assert model["mimics"] == []
    instance = str(ROOT / f"data/robots/{name}.isaac.yaml")
    config = robot_module(name).config(instance)
    backend = create_robot_backend(
        ROOT / f"data/robots/{name}.isaac.yaml",
        SimpleNamespace(physics_hz=120),
        tmp_path,
    )
    assert backend.robot_id == config.robot_id
    old = ET.parse(
        ROOT
        / "lia-sim/src/lia_sim/assets/robots/lychee_dual_fr3_lsharpa_rg20/lychee_dual_fr3_lsharpa_rg20.urdf"
    ).getroot()
    new = ET.parse(model["robot_path"]).getroot()

    def parameters(element):
        clone = ET.fromstring(ET.tostring(element))
        for mesh in clone.findall(".//mesh"):
            mesh.set("filename", Path(mesh.get("filename")).name)
        return ET.canonicalize(ET.tostring(clone, encoding="unicode"), strip_text=True)

    for tag in ("link", "joint"):
        for element in old.findall(tag):
            item = element.get("name")
            if (
                item in ("lychee_root", "dual_arm_45_base_link")
                or "_fr3v2_" in item
                or item
                in (
                    "left_base",
                    "right_base",
                    "lychee_root_to_dual_arm_45_base_link",
                    "dual_arm_45_base_link_to_left_base",
                    "dual_arm_45_base_link_to_right_base",
                )
            ):
                if tag == "joint" and element.find("child").get("link") in (
                    "left_hand_flange",
                    "right_g20_base_link",
                ):
                    continue
                assert parameters(new.find(f"{tag}[@name='{item}']")) == parameters(
                    element
                ), item
    physical = {joint.get("name"): joint for joint in new.findall("joint")}
    space = getattr(robot_module(name), name)(instance).info.action_space
    for joint, lower, upper in zip(
        space.semantics.dim_labels, space.low, space.high, strict=True
    ):
        assert joint in physical
        limit = physical[joint].find("limit")
        assert (lower, upper) == (float(limit.get("lower")), float(limit.get("upper")))
    controllers = controller_config(
        model, config, 120, protocol=load_device_protocol(name, model)
    )
    names = [
        joint
        for group in ("left_arm", "right_arm", "left_hand", "right_hand")
        for joint in controllers[group + "_controller"]["ros__parameters"]["joints"]
    ]
    assert len(names) == len(set(names)) == count


@pytest.mark.parametrize(
    "loader,hand", [(sharpa_model, "sharpa"), (wuji_model, "wuji")]
)
def test_official_left_and_right_hand_parameters_and_meshes_are_preserved(loader, hand):
    model = loader()
    model_path = Path(model["robot_path"])
    assembled = ET.parse(model_path).getroot()
    for side in ("left", "right"):
        if hand == "sharpa":
            source = (
                ROOT
                / f"ros2/src/vendor/sharpa_description/wave_01/{side}_sharpa_wave/{side}_sharpa_wave.urdf"
            )
        else:
            source = (
                ROOT
                / f"ros2/src/vendor/wuji_description/hand2/hand2_beta2/body/urdf/{side}-ros.urdf"
            )
        official = ET.parse(source).getroot()
        for tag in ("link", "joint"):
            for element in official.findall(tag):
                actual = assembled.find(f"{tag}[@name='{element.get('name')}']")
                assert actual is not None
                a, b = (
                    ET.fromstring(ET.tostring(actual)),
                    ET.fromstring(ET.tostring(element)),
                )
                for mesh in a.findall(".//mesh"):
                    path = (model_path.parent / mesh.get("filename")).resolve()
                    reference = (
                        source.parent / "meshes" / Path(mesh.get("filename")).name
                        if hand == "sharpa"
                        else source.parent.parent
                        / "meshes"
                        / side
                        / Path(mesh.get("filename")).name
                    )
                    assert path.read_bytes() == reference.read_bytes()
                    mesh.set("filename", Path(mesh.get("filename")).name)
                for mesh in b.findall(".//mesh"):
                    mesh.set("filename", Path(mesh.get("filename")).name)
                assert ET.canonicalize(
                    ET.tostring(a, encoding="unicode"), strip_text=True
                ) == ET.canonicalize(
                    ET.tostring(b, encoding="unicode"), strip_text=True
                )


def test_wuji_hands_extend_outward_from_both_franka_flanges():
    assembled = ET.parse(wuji_model()["robot_path"]).getroot()
    ros_assembly = ET.parse(
        ROOT
        / "ros2/src/lia_robot_description/robots/lia_dual_fr3_wuji/lia_dual_fr3_wuji.urdf.xacro"
    ).getroot()

    def transform(joint):
        origin = joint.find("origin")
        roll, pitch, yaw = map(float, origin.get("rpy", "0 0 0").split())
        cr, cp, cy = np.cos([roll, pitch, yaw])
        sr, sp, sy = np.sin([roll, pitch, yaw])
        pose = np.eye(4)
        pose[:3, :3] = [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
        pose[:3, 3] = list(map(float, origin.get("xyz", "0 0 0").split()))
        return pose

    parents = {
        joint.find("child").get("link"): joint for joint in assembled.findall("joint")
    }
    for side, prefix in [("left", "l"), ("right", "r")]:
        wrist = prefix + "_wrist"
        mount = parents[wrist]
        flange_pose = transform(mount)
        # The official Hand 2 model grows along wrist -Z; the FR3 tool grows
        # along flange +Z. Zero rotation buries the hand inside the forearm.
        assert (flange_pose[:3, :3] @ [0, 0, -1])[2] > 0.99, side
        ros_mount = ros_assembly.find(f"joint[@name='{mount.get('name')}']")
        assert ET.canonicalize(
            ET.tostring(mount, encoding="unicode"), strip_text=True
        ) == ET.canonicalize(
            ET.tostring(ros_mount, encoding="unicode"), strip_text=True
        )
        for finger in [
            "thumb",
            "index_finger",
            "middle_finger",
            "ring_finger",
            "pinky",
        ]:
            link = prefix + "_" + finger + "_tip"
            fingertip_pose = np.eye(4)
            while link != wrist:
                joint = parents[link]
                fingertip_pose = transform(joint) @ fingertip_pose
                link = joint.find("parent").get("link")
            assert (flange_pose @ fingertip_pose)[2, 3] > 0.02, (side, finger)


@pytest.mark.parametrize(
    "name,loader", [("franka_sharpa", sharpa_model), ("franka_wuji", wuji_model)]
)
def test_both_hand_protocols_map_named_rad_commands_and_reject_crossed_hands(
    name, loader
):
    model = loader()
    protocol = load_device_protocol(name, model)
    for group, names in protocol.hand_names.items():
        expected = [0.01 * (index + 1) for index in range(len(names))]
        wire = protocol.hand_codecs[group].wire
        assert protocol.hand_command(group, wire[::-1], expected[::-1]) == expected
        measured = dict(zip(names, expected, strict=True))
        state_names, values = protocol.hand_state(group, measured)
        assert tuple(state_names) == wire
        assert values == expected
        for bad_names, bad_values in (
            (wire[:-1], expected[:-1]),
            ((wire[0],) * len(wire), expected),
            (wire, [float("nan")] * len(wire)),
            (wire, [99.0] * len(wire)),
        ):
            with pytest.raises(ValueError):
                protocol.hand_command(group, bad_names, bad_values)
    if name == "franka_wuji":
        with pytest.raises(ValueError):
            protocol.hand_command(
                "right_hand", protocol.hand_codecs["left_hand"].wire, [0.1] * 20
            )

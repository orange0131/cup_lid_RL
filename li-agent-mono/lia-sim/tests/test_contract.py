import math
import json
import shutil
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from lia_sim.robots import robot_module
from lia_sim.robots.franka_lsharpa_rg20 import assets
from lia_sim.robots.franka_lsharpa_rg20.assets import load_model
from lia_sim.config import load_sim_config
from lia_sim.robots.franka_lsharpa_rg20.protocol import (
    DeviceProtocol,
    controller_config,
)


INSTANCE = (
    Path(__file__).resolve().parents[2] / "data/robots/franka_lsharpa_rg20.isaac.yaml"
)


def test_packaged_scene_and_robot_agree():
    scene = load_model()
    robot = robot_module("franka_lsharpa_rg20").config(str(INSTANCE))
    assert robot.robot_id == "isaac"
    assert robot.use_sim_time
    protocol = DeviceProtocol(scene)
    assert len(protocol.joint_names) == 52
    assert len(scene["mimics"]) == 5
    assert len(protocol.hand_names["left_hand"]) == 22
    assert len(protocol.hand_names["right_hand"]) == 16
    assert "isaacsim" not in sys.modules


@pytest.fixture
def model_file(tmp_path, monkeypatch):
    config = json.loads(assets.CONFIG.read_text())
    source = (assets.CONFIG.parent / config["robot_urdf"]).resolve()
    target = tmp_path / source.name
    shutil.copyfile(source, target)
    (tmp_path / "meshes").symlink_to(source.parent / "meshes", target_is_directory=True)
    config["robot_urdf"] = target.name
    config_path = tmp_path / "model.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(assets, "CONFIG", config_path)
    return target


def test_model_geometry_can_be_updated(model_file):
    tree = ET.parse(model_file)
    tree.getroot().find(".//inertial/mass").set("value", "2.5")
    tree.write(model_file)
    model = load_model()
    loaded = ET.parse(model["robot_path"]).getroot()
    assert float(loaded.find(".//inertial/mass").get("value")) == 2.5
    assert len(model["joints"]) == 52


def test_model_still_rejects_missing_mesh(model_file):
    tree = ET.parse(model_file)
    tree.getroot().find(".//mesh").set("filename", "missing.stl")
    tree.write(model_file)
    with pytest.raises(FileNotFoundError, match="Missing robot mesh"):
        load_model()


def test_model_still_rejects_inconsistent_joint_limits(model_file):
    tree = ET.parse(model_file)
    limit = tree.getroot().find("joint[@name='left_fr3v2_joint1']/limit")
    limit.set("upper", "1.0")
    tree.write(model_file)
    with pytest.raises(ValueError, match="limits disagree"):
        load_model()


def test_runtime_config_rejects_unknown_and_invalid_values():
    assert load_sim_config(overrides=["seed=42", "headless=true"]).seed == 42
    assert (
        load_sim_config(overrides=["physics_device=cuda:0"]).physics_device == "cuda:0"
    )
    assert load_sim_config().physics_device == "cpu"
    for override in (
        "physics_hz=0",
        "duration_s=-1",
        "seed=-1",
        "assembly=other",
        "camera_hz=inf",
        "physics_device=gpu",
        "physics_device=cuda:-1",
    ):
        with pytest.raises(ValueError):
            load_sim_config(overrides=[override])


@pytest.mark.parametrize("count", [0, 128, 255])
def test_g20_affine_mapping_preserves_sdk_direction_and_reserved_slots(count):
    protocol = DeviceProtocol(load_model())
    packet = [float(count)] * 20
    packet[11:15] = [math.nan] * 4  # Reserved SDK slots have no actuators.
    angles = protocol.g20_command(packet)
    names = protocol.hand_names["right_hand"]
    ordered = dict(zip(names, angles, strict=True))
    limits = protocol.limits[names[0]]
    assert ordered[names[0]] == pytest.approx(
        limits[1] - count / 255 * (limits[1] - limits[0])
    )
    lo, hi = protocol.limits[names[6]]
    assert ordered[names[6]] == pytest.approx(lo + count / 255 * (hi - lo))
    # Decode actual positions by name, independent of broadcaster ordering.
    decoded = protocol.g20_state(ordered)
    assert decoded[11:15] == [0.0] * 4
    assert all(decoded[i] == count for i in (*range(11), *range(15, 20)))


def test_hand_commands_reject_invalid_values_and_mapping():
    protocol = DeviceProtocol(load_model())
    for packet in ([0.0] * 19, [math.nan] * 20, [-1.0] * 20, [256.0] * 20, [1.5] * 20):
        with pytest.raises(ValueError):
            protocol.g20_command(packet)
    names = protocol.hand_names["left_hand"]
    targets = [protocol.limits[name][0] for name in names]
    assert (
        protocol.sharpa_command(list(reversed(names)), list(reversed(targets)))
        == targets
    )
    for bad_names, values in (
        (names[:-1], targets),
        ([names[0]] * 22, targets),
        (names, [math.nan] * 22),
    ):
        with pytest.raises(ValueError):
            protocol.sharpa_command(bad_names, values)


def test_controllers_cover_each_independent_joint_once():
    scene = load_model()
    config = controller_config(
        scene, robot_module("franka_lsharpa_rg20").config(str(INSTANCE)), 120
    )
    joints = []
    for name in (
        "left_arm_controller",
        "right_arm_controller",
        "left_hand_controller",
        "right_hand_controller",
    ):
        params = config[name]["ros__parameters"]
        joints.extend(params["joints"])
    assert len(joints) == len(set(joints)) == 52
    assert set(joints) == {item["name"] for item in scene["joints"]}
    assert not config["left_arm_controller"]["ros__parameters"]["open_loop_control"]


def test_sharpa_measured_limit_residual_can_be_held_but_real_overshoot_is_rejected():
    protocol = DeviceProtocol(load_model())
    names = protocol.hand_names["left_hand"]
    targets = [protocol.limits[name][0] for name in names]
    targets[0] -= 1e-7
    assert protocol.sharpa_command(names, targets)[0] == protocol.limits[names[0]][0]
    targets[0] -= 0.01
    with pytest.raises(ValueError, match="limits"):
        protocol.sharpa_command(names, targets)

"""CPU-only tests for UR native evidence gates; no ROS connections or Isaac."""

from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from lia_sim.validate_ur import (
    AcceptanceFailure,
    JOINTS,
    bounded_target,
    native_positions,
    verify_motion,
    verify_profile,
    verify_reset,
    verify_stop,
)


def sample(*, sequence=1, stamp=1_000_000_000, epoch=0, value=0.0):
    return {
        "sequence": sequence,
        "source_time_ns": stamp,
        "epoch": epoch,
        "positions": dict.fromkeys(JOINTS, value),
    }


@pytest.mark.parametrize(
    "current,expected", [(0.0, 0.06), (0.98, 0.92), (-0.98, -0.92)]
)
def test_targets_preserve_limits_without_clipping(current, expected):
    assert bounded_target(current, -1.0, 1.0) == pytest.approx(expected)


@pytest.mark.parametrize(
    "args",
    [
        (float("nan"), -1.0, 1.0),
        (1.1, -1.0, 1.0),
        (0.0, -0.01, 0.01),
        (0.0, -1.0, 1.0, 0.0),
        (0.0, -1.0, 1.0, float("inf")),
    ],
)
def test_no_valid_bounded_native_motion_fails(args):
    with pytest.raises(AcceptanceFailure):
        bounded_target(*args)


@pytest.mark.parametrize("change", ["missing", "extra", "nan", "zero_time", "boolean"])
def test_native_samples_require_all_six_real_joints_and_time(change):
    measured = sample()
    if change == "missing":
        del measured["positions"][JOINTS[-1]]
    elif change == "extra":
        measured["positions"]["foreign"] = 0.0
    elif change == "nan":
        measured["positions"][JOINTS[0]] = float("nan")
    elif change == "boolean":
        measured["positions"][JOINTS[0]] = True
    else:
        measured["source_time_ns"] = 0
    with pytest.raises(AcceptanceFailure):
        native_positions(measured)


def test_native_motion_reports_unmodified_actual_error_for_all_six():
    before, after = sample(), sample(sequence=2, stamp=2_000_000_000, value=0.055)
    original = deepcopy(after)
    result = verify_motion(before, after, dict.fromkeys(JOINTS, 0.06))
    assert set(result) == set(JOINTS)
    assert result[JOINTS[0]]["error_rad"] == pytest.approx(0.005)
    assert after == original


@pytest.mark.parametrize(
    "change", ["stale", "rewind", "wrong_direction", "not_moved", "error", "no_request"]
)
def test_invalid_native_motion_cannot_pass_on_command_success(change):
    before, after = sample(), sample(sequence=2, stamp=2_000_000_000, value=0.06)
    target = 0.06
    if change == "stale":
        after["source_time_ns"] = before["source_time_ns"]
    elif change == "rewind":
        after["epoch"] = 1
    elif change == "wrong_direction":
        after["positions"][JOINTS[0]] = -0.06
    elif change == "not_moved":
        after["positions"][JOINTS[0]] = 0.001
    elif change == "error":
        after["positions"][JOINTS[0]] = 0.2
    else:
        target = 0.0
    with pytest.raises(AcceptanceFailure):
        verify_motion(before, after, {JOINTS[0]: target})


def test_confirmed_stop_checks_interval_and_every_joint():
    first = sample()
    last = sample(sequence=3, stamp=1_500_000_000)
    middle = sample(sequence=2, stamp=1_250_000_000, value=0.001)
    result = verify_stop([first, middle, last])
    assert result["source_duration_s"] == 0.5
    assert result["excursion_rad"][JOINTS[-1]] == 0.001
    middle["positions"][JOINTS[-1]] = 0.02
    with pytest.raises(AcceptanceFailure, match="continued moving"):
        verify_stop([first, middle, last])


@pytest.mark.parametrize(
    "samples",
    [
        [],
        [sample()],
        [sample(), sample(sequence=2, stamp=1_100_000_000)],
        [sample(), sample(sequence=2, stamp=1_600_000_000, epoch=1)],
        [sample(), sample(sequence=1, stamp=1_600_000_000)],
    ],
)
def test_stop_without_complete_fresh_same_epoch_evidence_fails(samples):
    with pytest.raises(AcceptanceFailure):
        verify_stop(samples)


def test_reset_needs_new_native_epoch_not_only_service_ack_or_new_timestamp():
    before = sample()
    for after in (
        sample(sequence=2, stamp=2_000_000_000),
        sample(epoch=1, stamp=100_000_000),
    ):
        with pytest.raises(AcceptanceFailure, match="rewind"):
            verify_reset(before, after)
    result = verify_reset(before, sample(sequence=2, stamp=100_000_000, epoch=1))
    assert result["after_epoch"] == 1


@pytest.mark.parametrize("name", ["ur5e", "ur10e"])
def test_runtime_identity_requires_exact_existing_profile(name):
    from lia_robots import create_robot, load_robot_config

    config = load_robot_config(name)
    robot = create_robot(config)
    runtime = {
        "robots": [
            {"robot_id": config.robot_id, "robot_type": name, "config": asdict(config)}
        ],
        "ros_domain_id": "229",
        "clock_source": "isaac_physics",
        "backend": "PhysX",
    }
    ready = {"robot_ids": [config.robot_id]}
    verify_profile(config, robot.describe(), runtime, ready, "229")
    with pytest.raises(AcceptanceFailure, match="runtime"):
        verify_profile(config, robot.describe(), runtime, ready, "230")
    changed = deepcopy(runtime)
    changed["robots"][0]["config"]["namespace"] = "/different"
    with pytest.raises(AcceptanceFailure, match="runtime"):
        verify_profile(config, robot.describe(), changed, ready, "229")
    with pytest.raises(AcceptanceFailure, match="profile"):
        verify_profile(
            config,
            replace(robot.describe(), optional_planning_backends=("moveit",)),
            runtime,
            ready,
            "229",
        )


@pytest.mark.parametrize(
    "encoding,data",
    [("rgb8", bytes([255, 0, 0] * 2)), ("rgba8", bytes([0, 0, 0, 255] * 2))],
)
def test_uniform_color_or_alpha_does_not_fake_rgb_evidence(encoding, data, tmp_path):
    from types import SimpleNamespace
    from lia_sim.validate_ur import _cameras

    frame = SimpleNamespace(
        encoding=encoding, width=2, height=1, step=len(data), data=data
    )
    sample = SimpleNamespace(payload=frame, source_time_ns=1, clock_id="ros_sim")
    robot = SimpleNamespace(
        observe=lambda: SimpleNamespace(
            samples={"camera.overview": sample}, clock_id="ros_sim"
        )
    )
    with pytest.raises(AcceptanceFailure, match="nonuniform"):
        _cameras(robot, tmp_path, "test")


def test_rgb_evidence_preserves_payload_with_stride_and_timestamps(tmp_path):
    from types import SimpleNamespace
    from lia_sim.validate_ur import _cameras

    data = bytes([0, 0, 0, 255, 100, 50, 9, 9])
    frame = SimpleNamespace(encoding="rgb8", width=2, height=1, step=8, data=data)
    sample = SimpleNamespace(payload=frame, source_time_ns=123, clock_id="ros_sim")
    robot = SimpleNamespace(
        observe=lambda: SimpleNamespace(
            samples={"camera.overview": sample}, clock_id="ros_sim"
        )
    )
    result = _cameras(robot, tmp_path, "test")["camera.overview"]
    assert result["source_time_ns"] == 123 and result["step"] == 8
    assert (tmp_path / "test-overview.raw").read_bytes() == data
    assert result["rgb_spatial_std"] > 1.0
    sample.clock_id = "different"
    with pytest.raises(AcceptanceFailure, match="timestamps"):
        _cameras(robot, tmp_path, "bad-clock")


@pytest.mark.parametrize(
    "translation,rotation,passes",
    [(0.0, 0.0, True), (0.001, 0.0, False), (0.0, 0.01, False)],
)
def test_tcp_comparison_uses_actual_oracle_pose_and_fixed_tolerances(
    translation, rotation, passes
):
    import math
    from types import SimpleNamespace
    from lia_robots import Pose
    from lia_sim.validate_ur import _fk

    actual = {
        "translation_m": [translation, 0.0, 0.0],
        "quaternion_xyzw": [0.0, 0.0, math.sin(rotation / 2), math.cos(rotation / 2)],
    }
    snapshot = {"native_joint_sample": sample(), "artifact": "raw-native-snapshot.json"}
    oracle = SimpleNamespace(
        snapshot=lambda name: snapshot, relative_pose=lambda *args: actual
    )
    robot = SimpleNamespace(
        kinematics=SimpleNamespace(
            model=SimpleNamespace(tcp_frames={"arm": "tool0"}, root_frame="base_link")
        ),
        configuration=lambda values: values,
        fk=lambda request: SimpleNamespace(
            poses={"tool0": Pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))}
        ),
    )
    if passes:
        result = _fk(robot, oracle, "test")
        assert result["native"] is actual and result["snapshot"] == snapshot["artifact"]
    else:
        with pytest.raises(AcceptanceFailure, match="TCP FK"):
            _fk(robot, oracle, "test")

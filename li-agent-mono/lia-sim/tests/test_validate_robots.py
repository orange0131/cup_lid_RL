"""CPU checks for the independent native acceptance oracle and its failure gates."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lia_sim.validate_robots import (
    AcceptanceFailure,
    Evidence,
    NativeFeedback,
    Tolerances,
    check_coverage,
    check_mimics,
    pose_error,
    source_frame_mapping,
    urdf_zero_frames,
    validate_frozen_times,
    public_state_from_native,
    quantization_bounds,
    tracking_errors,
    FrozenOracle,
    pose_dict,
    validate_model_correspondence,
    validate_frozen_joint_alignment,
    AcceptanceRun,
    wait_native_settle,
    wait_native_partial_motion,
    wait_native_reset,
    legal_action_duration,
    check_native_home,
    check_alternate_seed,
    check_ik_solution_state,
    raw_native_robot_state,
    native_fcl_budget,
    arm_task_frames,
    native_hand_collision_link,
    require_control_refusal,
    is_exclusive_ownership_refusal,
    acceptance_selection,
)


def _source(tmp_path):
    path = tmp_path / "probe.urdf"
    path.write_text("""<robot name="probe">
      <link name="root"/><link name="moving"/><link name="fixed"/>
      <joint name="axis" type="revolute"><parent link="root"/>
        <child link="moving"/><origin xyz="1 0 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/><limit lower="-1" upper="1"/></joint>
      <joint name="tip" type="fixed"><parent link="moving"/>
        <child link="fixed"/><origin xyz="0 .2 0" rpy="0 0 0"/></joint>
    </robot>""")
    return path


def test_source_frame_offset_follows_native_body_without_fk_oracle(tmp_path):
    source = _source(tmp_path)
    original = urdf_zero_frames(source)
    assert original["moving"][0, 3] == 1
    # Imported moving body's local coordinates are shifted by an importer.
    native = original["moving"].copy()
    native[1, 3] = 0.1
    entries = {"root": ("/Robot/root", np.eye(4)), "moving": ("/Robot/moving", native)}
    mapping = source_frame_mapping(source, np.eye(4), entries)
    assert set(mapping) == {"root", "moving", "fixed"}
    correction = np.array(mapping["fixed"]["native_from_source"])
    assert correction[1, 3] == pytest.approx(0.1)
    # The offset is fixed to the native body; a later native rotation moves it.
    measured = np.eye(4)
    measured[:2, :2] = [[0, -1], [1, 0]]
    measured[0, 3] = 2
    assert (measured @ correction)[:3, 3] == pytest.approx([1.9, 0, 0])
    assert mapping["fixed"]["collapsed_fixed_chain"] == ["fixed"]


def test_missing_movable_link_is_never_replaced_by_fixed_ancestor(tmp_path):
    with pytest.raises(AcceptanceFailure, match="movable"):
        source_frame_mapping(
            _source(tmp_path), np.eye(4), {"root": ("/Robot/root", np.eye(4))}
        )


def test_frame_mapping_rejects_nonrigid_import_transform(tmp_path):
    scale = np.eye(4)
    scale[0, 0] = 2
    with pytest.raises(AcceptanceFailure, match="rigid"):
        source_frame_mapping(
            _source(tmp_path),
            np.eye(4),
            {"root": ("/root", scale), "moving": ("/moving", np.eye(4))},
        )


def test_pose_residual_accounts_for_rotation_and_quaternion_sign():
    a = {"translation_m": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}
    b = {"translation_m": [0.003, 0, 0], "quaternion_xyzw": [0, 0, 1, 0]}
    assert pose_error(a, b) == pytest.approx((0.003, math.pi))
    assert pose_error(a, {**a, "quaternion_xyzw": [0, 0, 0, -1]}) == (0, 0)


@pytest.mark.parametrize("world_shift", (False, True))
def test_native_root_in_moving_tcp_uses_inverse_pose_and_cancels_world_transform(
    world_shift,
):
    from scipy.spatial.transform import Rotation

    oracle = object.__new__(FrozenOracle)
    oracle.root = "root"
    root, tcp = np.eye(4), np.eye(4)
    root[:3, 3], tcp[:3, 3] = (3.0, 4.0, 0.2), (3.0, 5.0, 0.2)
    tcp[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    if world_shift:
        common = np.eye(4)
        common[:3, :3] = Rotation.from_euler("xyz", (0.4, -0.2, 1.2)).as_matrix()
        common[:3, 3] = (-2.0, 0.3, 2.0)
        root, tcp = common @ root, common @ tcp
    snapshot = {
        "world_from_source_links": {"root": pose_dict(root), "tcp": pose_dict(tcp)}
    }
    inverse = oracle.relative_pose(snapshot, "root", "tcp")
    expected = {
        "translation_m": [-1.0, 0.0, 0.0],
        "quaternion_xyzw": [0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5)],
    }
    assert pose_error(inverse, expected) == pytest.approx((0.0, 0.0), abs=1e-14)
    assert pose_error(inverse, oracle.relative_pose(snapshot, "tcp"))[
        1
    ] == pytest.approx(math.pi)
    snapshot["world_from_source_links"].pop("tcp")
    with pytest.raises(AcceptanceFailure, match="frame/reference missing"):
        oracle.relative_pose(snapshot, "root", "tcp")


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("franka_lsharpa_rg20", {"mimic_compliance": (120.0, 1.2)}),
        ("franka_sharpa", {}),
        ("franka_wuji", {}),
    ],
)
def test_fixed_backend_authors_g20_compliance_without_changing_other_assemblies(
    kind, expected, monkeypatch, tmp_path
):
    import importlib
    import sys
    from types import ModuleType
    from lia_sim import validate_robots

    backend_type = importlib.import_module("lia_sim.robots." + kind).FrankaBackend
    backend = object.__new__(backend_type)
    backend.runtime = SimpleNamespace(physics_hz=120)
    backend.model = {"robot_path": "source.urdf"}
    backend.imported, backend.output, backend.prim_path = (
        "imported.usd",
        tmp_path,
        "/Robot",
    )
    calls = []
    physics = ModuleType("lia_sim.robots.dual_franka.physics")

    def populate(stage, imported, model, output, prim_path, **options):
        calls.append((stage, imported, model, output, prim_path, options))
        return "/Robot/root"

    physics.populate = populate
    monkeypatch.setitem(sys.modules, physics.__name__, physics)
    exports = []
    monkeypatch.setattr(
        validate_robots,
        "export_native_frames",
        lambda *args: exports.append(args) or {"native": "measured"},
    )
    stage = object()
    backend.populate(stage)
    assert calls == [
        (stage, "imported.usd", backend.model, tmp_path, "/Robot", expected)
    ]
    assert exports == [(stage, "source.urdf", "/Robot", tmp_path)]
    assert backend.articulation == "/Robot/root"


def test_complete_coverage_includes_both_hands_and_all_source_links():
    required = {
        "left_arm": {"flange_l"},
        "right_arm": {"flange_r"},
        "left_hand": {"thumb_l", "index_l"},
        "right_hand": {"thumb_r", "index_r"},
    }
    seen = {group: set(frames) for group, frames in required.items()}
    check_coverage(required, seen, {"root", "flange_l"}, {"root", "flange_l"})
    seen["right_hand"].remove("index_r")
    with pytest.raises(AcceptanceFailure, match="index_r"):
        check_coverage(required, seen, {"root", "flange_l"}, {"root", "flange_l"})
    with pytest.raises(AcceptanceFailure, match="source links"):
        check_coverage(required, required, {"root", "flange_l"}, {"root"})


def test_frozen_snapshot_rejects_pose_or_joint_time_skew():
    validate_frozen_times(100, {"root": 100, "tip": 100})
    with pytest.raises(AcceptanceFailure, match="skew"):
        validate_frozen_times(100, {"root": 100, "tip": 110})
    with pytest.raises(AcceptanceFailure, match="timestamp"):
        validate_frozen_times(0, {"root": 0})


def _joint_message(stamp, names=("axis",), values=(0.000123456789,)):
    seconds, nanos = divmod(stamp, 10**9)
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=seconds, nanosec=nanos)),
        name=list(names),
        position=list(values),
        velocity=[],
        effort=[],
    )


def test_raw_joint_feedback_preserves_precision_and_records_epoch(tmp_path):
    feedback = NativeFeedback(tmp_path / "native.jsonl")
    feedback.receive(_joint_message(200))
    feedback.receive(_joint_message(210))
    feedback.receive(_joint_message(10))  # reset starts another source epoch
    assert feedback.latest()["epoch"] == 1
    assert feedback.latest()["positions"]["axis"] == 0.000123456789
    records = [
        json.loads(line)
        for line in (tmp_path / "native.jsonl").read_text().splitlines()
    ]
    assert [record["source_time_ns"] for record in records] == [200, 210, 10]
    assert records[-1]["name"] == ["axis"]
    assert records[-1]["position"] == [0.000123456789]
    feedback.close()


def test_native_journal_recovers_every_sample_across_actual_default_cache_boundary(
    tmp_path,
):
    native = NativeFeedback(tmp_path / "native.jsonl")
    expected = []
    try:
        assert native.samples.maxlen == 20000
        for sequence in range(1, native.samples.maxlen + 4):
            stamp = sequence if sequence <= 10000 else sequence - 10000
            message = _joint_message(
                stamp,
                ("leader", "measured_follower"),
                (
                    0.200000123456789 + sequence * 1e-8,
                    0.310000987654321 - sequence * 1e-8,
                ),
            )
            message.velocity, message.effort = (
                [0.01, -0.02],
                [0.000123456789, -0.000987654321],
            )
            native.receive(message)
            expected.append(native.latest())
        assert len(native.samples) == native.samples.maxlen == 20000
        recovered = native.since(0)
        assert recovered == expected and len(recovered) == 20003
        assert recovered[9999]["epoch"] == 0 and recovered[10000]["epoch"] == 1
        assert [sample["sequence"] for sample in recovered] == list(range(1, 20004))
        assert (
            recovered[0]["positions"]["measured_follower"]
            != recovered[0]["positions"]["leader"]
        )
        import hashlib

        evidence = native.journal_evidence()
        assert (
            evidence["cache_capacity"] == 20000
            and evidence["through_sequence"] == 20003
        )
        assert (
            evidence["captured_prefix_sha256"]
            == hashlib.sha256(native.path.read_bytes()).hexdigest()
        )
        assert evidence["raw_joint_values_and_timestamps_modified"] is False
        assert evidence["recoveries"] == [
            {
                "after_sequence": 0,
                "through_sequence": 20003,
                "returned_samples": 20003,
                "session_start_byte": 0,
                "through_byte": native.path.stat().st_size,
                "captured_prefix_sha256": evidence["captured_prefix_sha256"],
                "sequence_epoch_state_integrity_verified": True,
            }
        ]
        assert native.since(2) == expected[2:]
        assert native.since(native.count) == []
        native.close()
        assert native.since(0) == expected  # the durable evidence outlives the writer
    finally:
        native.close()


@pytest.mark.parametrize(
    "corruption",
    (
        "missing_first",
        "missing_middle",
        "duplicate",
        "truncated",
        "malformed_json",
        "wrong_epoch",
        "wrong_positions",
        "finite_edit",
        "nonfinite",
        "missing_file",
    ),
)
def test_native_journal_refuses_missing_corrupted_or_modified_evidence(
    tmp_path, corruption
):
    native = NativeFeedback(tmp_path / "native.jsonl", capacity=2)
    try:
        for stamp in (200, 210, 10, 20, 30):
            native.receive(
                _joint_message(
                    stamp,
                    ("leader", "follower"),
                    (0.200000123456789, 0.310000987654321),
                )
            )
        lines = native.path.read_text().splitlines(keepends=True)
        if corruption.startswith("missing_") and corruption != "missing_file":
            del lines[0 if corruption == "missing_first" else 2]
        elif corruption == "duplicate":
            lines[1] = lines[0]
        elif corruption == "truncated":
            lines[-1] = lines[-1][:-2]
        elif corruption == "malformed_json":
            lines[1] = "not-json\n"
        elif corruption != "missing_file":
            record = json.loads(lines[1])
            if corruption == "wrong_epoch":
                record["epoch"] = 1
            elif corruption == "wrong_positions":
                record["positions"]["follower"] = 0.0
            elif corruption == "finite_edit":
                record["position"][1] += 0.000000001
                record["positions"]["follower"] = record["position"][1]
            elif corruption == "nonfinite":
                record["position"][1] = math.nan
                record["positions"]["follower"] = math.nan
            lines[1] = json.dumps(record) + "\n"
        if corruption == "missing_file":
            native.path.unlink()
        else:
            native.path.write_text("".join(lines))
        with pytest.raises(AcceptanceFailure, match="journal"):
            native.since(0)
    finally:
        native.close()


def test_native_journal_pins_closed_span_without_blocking_new_feedback(
    tmp_path, monkeypatch
):
    import threading

    native = NativeFeedback(tmp_path / "native.jsonl", capacity=2)
    expected = []
    real_open = Path.open
    emitted = False
    try:
        for stamp in (200, 210, 10, 20, 30):
            native.receive(_joint_message(stamp))
            expected.append(native.latest())

        def open_with_new_feedback(path, mode="r", *args, **kwargs):
            nonlocal emitted
            if path == native.path and mode == "rb" and not emitted:
                emitted = True
                producer = threading.Thread(
                    target=native.receive, args=(_joint_message(40),)
                )
                producer.start()
                producer.join(timeout=2.0)
                assert not producer.is_alive(), (
                    "journal recovery blocked the native callback lock"
                )
            return real_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_with_new_feedback)
        assert native.since(0) == expected
        assert emitted and native.count == 6
        assert native.since(5) == [native.latest()]
        assert len(native.samples) == native.samples.maxlen == 2
        import hashlib

        recovery = native.journal_evidence()["recoveries"][0]
        assert recovery["through_sequence"] == recovery["returned_samples"] == 5
        assert (
            recovery["captured_prefix_sha256"]
            == hashlib.sha256(
                native.path.read_bytes()[: recovery["through_byte"]]
            ).hexdigest()
        )
    finally:
        native.close()


def test_native_journal_recovery_is_scoped_to_current_writer_session(tmp_path):
    path = tmp_path / "native.jsonl"
    path.write_text("earlier writer data that is outside this session\n")
    native = NativeFeedback(path, capacity=2)
    expected = []
    try:
        for stamp in (200, 210, 10, 20):
            native.receive(_joint_message(stamp))
            expected.append(native.latest())
        assert native.since(0) == expected
        assert [sample["sequence"] for sample in native.since(1)] == [2, 3, 4]
    finally:
        native.close()


@pytest.mark.parametrize("cursor", (-1, True, 0.5, 6))
def test_native_journal_refuses_invalid_or_future_cursor(tmp_path, cursor):
    native = NativeFeedback(tmp_path / "native.jsonl", capacity=2)
    try:
        for stamp in (200, 210, 10, 20, 30):
            native.receive(_joint_message(stamp))
        with pytest.raises(AcceptanceFailure, match="cursor"):
            native.since(cursor)
    finally:
        native.close()


def test_native_journal_recovery_cannot_hide_sticky_invalid_received_feedback(tmp_path):
    native = NativeFeedback(tmp_path / "native.jsonl", capacity=2)
    try:
        for stamp in (200, 210, 10, 20):
            native.receive(_joint_message(stamp))
        native.receive(_joint_message(30, values=(math.nan,)))
        with pytest.raises(AcceptanceFailure, match="Invalid native feedback"):
            native.since(0)
    finally:
        native.close()


def test_nonfinite_native_feedback_retains_raw_ieee_values_and_fails_permanently(
    tmp_path,
):
    import struct

    feedback = NativeFeedback(tmp_path / "native.jsonl")
    try:
        feedback.receive(_joint_message(200))
        bad = _joint_message(210, values=(math.nan,))
        bad.velocity, bad.effort = [math.inf], [-math.inf]
        feedback.receive(bad)
        with pytest.raises(AcceptanceFailure, match="Invalid native feedback"):
            feedback.latest()
        feedback.receive(_joint_message(220))
        with pytest.raises(AcceptanceFailure, match="Invalid native feedback"):
            feedback.latest()
        records = [
            json.loads(line)
            for line in (tmp_path / "native-invalid.jsonl").read_text().splitlines()
        ]
        assert len(records) == 1
        record = records[0]
        assert record["source_time_ns"] == 210
        assert record["valid_samples_before"] == 1
        assert record["name"] == ["axis"]
        assert record["position_float64_le_hex"] == [
            struct.pack("<d", bad.position[0]).hex()
        ]
        assert record["velocity_float64_le_hex"] == [struct.pack("<d", math.inf).hex()]
        assert record["effort_float64_le_hex"] == [struct.pack("<d", -math.inf).hex()]
        assert "names/positions" in record["error"]
    finally:
        feedback.close()


def _settle_sample(sequence, seconds, *, follower=0.3, velocity=0.0, epoch=0):
    return {
        "sequence": sequence,
        "epoch": epoch,
        "source_time_ns": 100 + round(seconds * 1e9),
        "name": ["lead", "follower"],
        "position": [0.2, follower],
        "positions": {"lead": 0.2, "follower": follower},
        "velocity": [velocity, velocity],
    }


class _NativeSequence:
    def __init__(self, samples):
        self.samples, self.index = samples, -1

    def latest(self, **kwargs):
        self.index += 1
        if self.index >= len(self.samples):
            raise TimeoutError("missing next raw sample")
        return self.samples[self.index]

    def since(self, sequence):
        return [
            sample
            for sample in self.samples[: self.index + 1]
            if sample["sequence"] > sequence
        ]


def _reset_sample(sequence, source_ns, *, epoch=0, received_s=0.0):
    sample = _settle_sample(sequence, 0.0, epoch=epoch)
    sample.update(
        source_time_ns=source_ns, received_monotonic_ns=round(received_s * 1e9)
    )
    return sample


def test_reset_fence_ignores_cached_old_epoch_and_requires_measured_complete_restart():
    before = _reset_sample(100, 62_233_336_579, received_s=9.0)
    samples = [
        _reset_sample(101, 62_266_669_914, received_s=10.01),
        _reset_sample(102, 366_666_685, epoch=1, received_s=15.16),
    ]
    wall = iter((10.01, 10.01, 15.17, 15.17))
    records = []
    ready = wait_native_reset(
        _NativeSequence(samples),
        before,
        {"lead", "follower"},
        wall_start_s=10.0,
        wall_clock=lambda: next(wall),
        on_sample=records.append,
    )
    assert ready is samples[-1]
    assert records[0]["ready"] is False
    assert records[1]["ready"] is True
    assert records[1]["wall_elapsed_s"] == pytest.approx(5.17)
    assert records[1]["source_time_ns"] == 366_666_685
    assert records[1]["required_joint_count"] == 2


def test_reset_fence_accepts_native_epoch_already_received_during_synchronous_reset():
    before = _reset_sample(20, 10_000_000_000, received_s=1.0)
    ready = _reset_sample(22, 200_000_000, epoch=1, received_s=6.0)
    native = _NativeSequence([ready])
    assert (
        wait_native_reset(
            native,
            before,
            {"lead", "follower"},
            wall_start_s=2.0,
            wall_clock=lambda: 6.1,
        )
        is ready
    )


def test_reset_fence_zero_source_or_pre_request_epoch_cannot_prove_readiness():
    before = _reset_sample(20, 10_000_000_000, received_s=1.0)
    samples = [
        _reset_sample(21, 100_000_000, epoch=1, received_s=1.9),
        _reset_sample(22, 0, epoch=2, received_s=2.1),
        _reset_sample(23, 200_000_000, epoch=2, received_s=2.2),
    ]
    records = []
    result = wait_native_reset(
        _NativeSequence(samples),
        before,
        {"lead", "follower"},
        wall_start_s=2.0,
        wall_clock=lambda: 2.3,
        on_sample=records.append,
    )
    assert result is samples[-1]
    assert [record["ready"] for record in records] == [False, False, True]


@pytest.mark.parametrize(
    "failure", ("missing_joint", "nonfinite_joint", "stale_sequence", "older_epoch")
)
def test_reset_fence_rejects_invalid_or_incomplete_raw_state(failure):
    before = _reset_sample(20, 10_000_000_000, epoch=1, received_s=1.0)
    sample = _reset_sample(21, 200_000_000, epoch=2, received_s=2.1)
    if failure == "missing_joint":
        sample["positions"].pop("follower")
    elif failure == "nonfinite_joint":
        sample["positions"]["follower"] = math.nan
    elif failure == "stale_sequence":
        sample["sequence"] = before["sequence"]
    else:
        sample["epoch"] = 0
    with pytest.raises(AcceptanceFailure):
        wait_native_reset(
            _NativeSequence([sample]),
            before,
            {"lead", "follower"},
            wall_start_s=2.0,
            wall_clock=lambda: 2.2,
        )


def test_reset_fence_keeps_one_wall_deadline_including_synchronous_reset_work():
    before = _reset_sample(20, 10_000_000_000, received_s=1.0)
    ready = _reset_sample(21, 200_000_000, epoch=1, received_s=31.9)
    wall = iter((31.9, 32.0))
    with pytest.raises(AcceptanceFailure, match="wall deadline"):
        wait_native_reset(
            _NativeSequence([ready]),
            before,
            {"lead", "follower"},
            wall_start_s=2.0,
            wall_clock=lambda: next(wall),
        )
    with pytest.raises(AcceptanceFailure, match="wall deadline"):
        wait_native_reset(
            _NativeSequence([]),
            before,
            {"lead", "follower"},
            wall_start_s=2.0,
            wall_clock=lambda: 32.0,
        )


def test_reset_fence_times_out_without_hiding_absent_native_restart():
    before = _reset_sample(20, 10_000_000_000, received_s=1.0)
    old = _reset_sample(21, 10_100_000_000, received_s=2.1)
    with pytest.raises(AcceptanceFailure, match="fresh native feedback"):
        wait_native_reset(
            _NativeSequence([old]),
            before,
            {"lead", "follower"},
            wall_start_s=2.0,
            wall_clock=lambda: 2.2,
        )


@pytest.mark.parametrize("complete", (True, False))
def test_reset_preparation_persists_raw_readiness_and_never_connects_to_incomplete_state(
    tmp_path, complete
):
    native = NativeFeedback(tmp_path / "native.jsonl")
    names, values = ("lead", "follower"), (0.200000123456789, 0.310000987654321)
    native.receive(_joint_message(62_233_336_579, names, values))
    events = []

    class Control:
        def set_seed(self, seed):
            events.append(("seed", seed))

        def reset(self):
            events.append(("reset",))
            native.receive(
                _joint_message(
                    366_666_685,
                    names if complete else names[:1],
                    values if complete else values[:1],
                )
            )

    class Robot:
        def close(self):
            events.append(("close",))

        def __enter__(self):
            measured = native.latest()
            assert measured["epoch"] == 1 and set(names) <= measured["positions"].keys()
            events.append(("enter",))

    run = object.__new__(AcceptanceRun)
    run.oracle = SimpleNamespace(native=native, control=Control())
    run.model = SimpleNamespace(moving_joints=names)
    run.evidence = Evidence(tmp_path, {}, Tolerances())
    try:
        if complete:
            with run.evidence.case("reset_probe"):
                fence = run.reset_native(Robot(), 42, "probe")
            assert fence["status"] == "passed"
            assert events == [("close",), ("seed", 42), ("reset",), ("enter",)]
        else:
            with pytest.raises(AcceptanceFailure, match="moving-joint"):
                with run.evidence.case("reset_probe"):
                    run.reset_native(Robot(), 42, "probe")
            assert events == [("close",), ("seed", 42), ("reset",)]
        fence = json.loads((tmp_path / "reset-fences" / "probe.json").read_text())
        assert fence["wall_timeout_s"] == 30.0
        assert fence["before_native_sample"]["source_time_ns"] == 62_233_336_579
        assert fence["required_moving_joints"] == ["follower", "lead"]
        assert fence["raw_feedback_artifact"] == str(native.path.resolve())
        record = run.evidence.report["checks"]["reset_probe"]["records"][0]
        assert record["kind"] == "native_reset_readiness"
        assert record["data"]["baseline_epoch"] == 0
        assert record["data"]["wall_timeout_s"] == 30.0
        if complete:
            assert fence["ready_native_sample"]["positions"] == dict(zip(names, values))
            assert (
                fence["ready_native_sample"]["epoch"]
                == record["data"]["ready_epoch"]
                == 1
            )
            assert fence["observed_samples"][-1]["ready"] is True
        else:
            assert fence["status"] == "failed" and fence["ready_native_sample"] is None
            assert (
                record["data"]["status"] == "failed"
                and record["data"]["ready_epoch"] is None
            )
    finally:
        native.close()


def test_native_settle_records_transient_lag_and_requires_all_joint_velocity_window():
    samples = [
        _settle_sample(1, 0, follower=0.34, velocity=0.1),
        _settle_sample(2, 0.1, follower=0.3015, velocity=0.005),
        _settle_sample(3, 0.2, follower=0.301, velocity=0.004),
        _settle_sample(4, 0.35, follower=0.3005, velocity=0.002),
    ]
    recorded = []
    result = wait_native_settle(
        _NativeSequence(samples),
        {"lead", "follower"},
        {"follower": {"joint": "lead", "multiplier": 1.5}},
        Tolerances(),
        on_samples=recorded.extend,
        wall_clock=lambda: 0.0,
    )
    assert result["joint_sequence"] == 4
    assert result["stable_source_s"] == pytest.approx(0.25)
    assert len(recorded) == 4
    assert recorded[0]["mimic_errors_rad"]["follower"] == pytest.approx(0.04)
    assert recorded[0]["qualified"] is False
    assert recorded[-1]["qualified"] is True
    assert recorded[-1]["velocities_rad_s"] == {"lead": 0.002, "follower": 0.002}


def test_native_settle_has_independent_source_and_wall_deadlines():
    relation = {"follower": {"joint": "lead", "multiplier": 1.5}}
    with pytest.raises(AcceptanceFailure, match="source-time deadline"):
        wait_native_settle(
            _NativeSequence(
                [
                    _settle_sample(1, 0, velocity=0.1),
                    _settle_sample(2, 5.01, velocity=0.1),
                ]
            ),
            {"lead", "follower"},
            relation,
            Tolerances(),
            wall_clock=lambda: 0.0,
        )
    wall = iter((0.0, 0.0, 31.0))
    with pytest.raises(AcceptanceFailure, match="wall deadline"):
        wait_native_settle(
            _NativeSequence(
                [
                    _settle_sample(1, 0, velocity=0.1),
                    _settle_sample(2, 0.1, velocity=0.1),
                ]
            ),
            {"lead", "follower"},
            relation,
            Tolerances(),
            wall_clock=lambda: next(wall),
        )


def test_native_settle_rejects_missing_joint_velocity_and_source_reset():
    first, second = _settle_sample(1, 0), _settle_sample(2, 0.25, epoch=1)
    with pytest.raises(AcceptanceFailure, match="epoch"):
        wait_native_settle(
            _NativeSequence([first, second]),
            {"lead", "follower"},
            {},
            Tolerances(),
            wall_clock=lambda: 0.0,
        )
    first["velocity"] = []
    with pytest.raises(AcceptanceFailure, match="velocities"):
        wait_native_settle(
            _NativeSequence([first]),
            {"lead", "follower"},
            {},
            Tolerances(),
            wall_clock=lambda: 0.0,
        )


def test_partial_motion_waits_for_measured_threshold_and_running_status():
    before = _settle_sample(0, 0)
    samples = [_settle_sample(1, 0.7), _settle_sample(2, 0.8), _settle_sample(3, 0.9)]
    for sample, delta in zip(samples, (0.0034161806106567383, 0.0051, 0.006)):
        sample["positions"]["lead"] += delta
    running = iter((True, False, True))
    recorded = []
    reached = wait_native_partial_motion(
        _NativeSequence(samples),
        before,
        "lead",
        0.005,
        is_done=lambda: False,
        is_running=lambda: next(running),
        on_sample=recorded.append,
        wall_clock=lambda: 0.0,
    )
    assert reached["sequence"] == 3
    assert recorded[0]["native_delta_rad"] == pytest.approx(0.0034161806106567383)
    assert recorded[1]["command_running"] is False
    assert recorded[-1]["source_elapsed_s"] == pytest.approx(0.9)
    assert recorded[-1]["native_delta_rad"] == pytest.approx(0.006)


def test_partial_motion_has_source_and_wall_deadlines_without_relaxing_displacement():
    before = _settle_sample(0, 0)
    with pytest.raises(AcceptanceFailure, match="source deadline"):
        wait_native_partial_motion(
            _NativeSequence([_settle_sample(1, 2.0)]),
            before,
            "lead",
            0.005,
            is_done=lambda: False,
            is_running=lambda: True,
            wall_clock=lambda: 0.0,
        )
    wall = iter((0.0, 15.0))
    with pytest.raises(AcceptanceFailure, match="wall deadline"):
        wait_native_partial_motion(
            _NativeSequence([]),
            before,
            "lead",
            0.005,
            is_done=lambda: False,
            is_running=lambda: True,
            wall_clock=lambda: next(wall),
        )
    with pytest.raises(AcceptanceFailure, match="fresh native feedback"):
        wait_native_partial_motion(
            _NativeSequence([]),
            before,
            "lead",
            0.005,
            is_done=lambda: False,
            is_running=lambda: True,
            wall_clock=lambda: 0.0,
        )


@pytest.mark.parametrize(
    "failure", ("completed", "epoch", "missing_joint", "nonfinite_joint")
)
def test_partial_motion_rejects_completed_command_reset_and_invalid_native_feedback(
    failure,
):
    before = _settle_sample(0, 0)
    sample = _settle_sample(1, 1.0)
    if failure == "epoch":
        sample["epoch"] = 1
    elif failure == "missing_joint":
        sample["positions"].pop("lead")
    elif failure == "nonfinite_joint":
        sample["positions"]["lead"] = math.nan
    with pytest.raises(AcceptanceFailure):
        wait_native_partial_motion(
            _NativeSequence([sample]),
            before,
            "lead",
            0.005,
            is_done=lambda: failure == "completed",
            is_running=lambda: True,
            wall_clock=lambda: 0.0,
        )


def test_action_duration_respects_actual_quintic_peaks_and_keeps_wall_budget():
    from lia_robots.core.types import JointSpec

    specs = {"axis": JointSpec("axis", "rad", -3, 3, 0.5, 1.0)}
    plan = legal_action_duration(specs, {"axis": 0.0}, {"axis": 0.42351}, 1.5, 30.0)
    duration = plan["selected_duration_s"]
    assert duration > 1.5
    assert 1.875 * 0.42351 / duration <= 0.5
    assert 10 / math.sqrt(3) * 0.42351 / duration**2 <= 1.0
    assert plan["requested_duration_s"] == 1.5
    assert plan["timeout_s_unchanged"] == 30.0
    with pytest.raises(AcceptanceFailure, match="wall timeout"):
        legal_action_duration(specs, {"axis": 0.0}, {"axis": 0.42351}, 1.5, 1.0)
    with pytest.raises(AcceptanceFailure, match="declared"):
        legal_action_duration(
            {"axis": JointSpec("axis", "rad", -3, 3)},
            {"axis": 0.0},
            {"axis": 0.1},
            1.5,
            30.0,
        )


def test_home_and_alternate_seed_gates_reject_arbitrary_or_duplicate_native_states():
    assert check_native_home({"axis": 0.00001}, {"axis": 0.0}, 0.03) == {
        "axis": 0.00001
    }
    with pytest.raises(AcceptanceFailure, match="deployment home"):
        check_native_home({"axis": 0.1}, {"axis": 0.0}, 0.03)
    with pytest.raises(AcceptanceFailure, match="initial"):
        check_native_home({}, {"axis": 0.0}, 0.03)
    with pytest.raises(AcceptanceFailure, match="alternate"):
        check_alternate_seed({"axis": 0.1}, {"axis": 0.1}, {"axis"}, 0.005)
    assert check_alternate_seed({"axis": 0.2}, {"axis": 0.1}, {"axis"}, 0.005) == {
        "axis": 0.1
    }


def _inverse_solution_contract():
    from lia_robots.models.computation import JointConfiguration
    from lia_robots.core.types import JointSpec

    description = SimpleNamespace(
        joints=(
            JointSpec("active", "rad", -0.5, 0.5),
            JointSpec("locked", "count", 0.0, 255.0),
        )
    )
    initial = JointConfiguration(
        {"active": 0.1, "locked": 80.25},
        {"active": "rad", "locked": "count"},
        "source-v1",
        "calibration-v1",
    )
    return description, initial


def test_inverse_ik_solution_contract_keeps_full_mixed_units_and_locked_precision():
    from dataclasses import replace

    description, initial = _inverse_solution_contract()
    solution = replace(initial, positions={"active": 0.3, "locked": 80.25})
    checked = check_ik_solution_state(description, initial, solution, ("active",))
    assert checked["full_state_joint_count"] == 2
    assert checked["locked_controls"] == ["locked"]
    assert checked["units"] == {"active": "rad", "locked": "count"}
    assert checked["model_version"] == "source-v1"
    assert checked["calibration_version"] == "calibration-v1"


@pytest.mark.parametrize(
    "failure",
    (
        "missing_state",
        "units",
        "model",
        "calibration",
        "limit",
        "inactive",
        "nonfinite",
    ),
)
def test_inverse_ik_solution_contract_rejects_invalid_execution_state(failure):
    from dataclasses import replace

    description, initial = _inverse_solution_contract()
    if failure == "missing_state":
        solution = replace(initial, positions={"active": 0.3}, units={"active": "rad"})
    elif failure == "units":
        solution = replace(initial, units={"active": "count", "locked": "count"})
    elif failure == "model":
        solution = replace(initial, model_version="foreign-model")
    elif failure == "calibration":
        solution = replace(initial, calibration_version="foreign-calibration")
    elif failure == "limit":
        solution = replace(initial, positions={"active": 0.50001, "locked": 80.25})
    elif failure == "inactive":
        solution = replace(initial, positions={"active": 0.3, "locked": 80.2500001})
    else:
        solution = SimpleNamespace(
            positions={"active": math.nan, "locked": 80.25},
            units=initial.units,
            model_version=initial.model_version,
            calibration_version=initial.calibration_version,
        )
    with pytest.raises(AcceptanceFailure):
        check_ik_solution_state(description, initial, solution, ("active",))


def test_raw_fcl_state_keeps_measured_mimic_and_full_precision_without_public_rounding():
    model = SimpleNamespace(moving_joints=("leader", "follower"), root_frame="root")
    raw = {
        "positions": {"leader": 0.200000123456789, "follower": 0.310000987654321},
        "source_time_ns": 1_123_456_789,
    }
    message = raw_native_robot_state(model, raw)
    assert message.joint_state.name == ["leader", "follower"]
    assert list(message.joint_state.position) == [
        raw["positions"]["leader"],
        raw["positions"]["follower"],
    ]
    assert message.joint_state.header.stamp.sec == 1
    assert message.joint_state.header.stamp.nanosec == 123_456_789
    assert message.is_diff is False
    with pytest.raises(AcceptanceFailure, match="complete"):
        raw_native_robot_state(model, {**raw, "positions": {"leader": 0.2}})


class _FclTransport:
    """Capture real ROS requests without starting a planning/native process."""

    def __init__(self, response):
        from threading import RLock

        self._lock = RLock()
        self.metadata = {"collision_links": ["root", "follower_link"]}
        self.requests, self.applied, self.response = [], [], response

    def _apply_environment(self, initial, environment):
        self.applied.append((initial, environment))

    def _call(self, name, request, timeout):
        assert name == "valid" and 0 < timeout <= 5.0
        self.requests.append(request)
        return self.response(len(self.requests))


def _fcl_run(tmp_path):
    from lia_robots.models.computation import Pose
    from lia_robots.planning.types import EnvironmentSnapshot

    run = object.__new__(AcceptanceRun)
    run.model = SimpleNamespace(moving_joints=("leader", "follower"), root_frame="root")
    run.evidence = Evidence(tmp_path, {}, Tolerances())
    environment = EnvironmentSnapshot(
        "native-test", "native-test-v1", "root", Pose((0, 0, 0), (0, 0, 0, 1)), ()
    )
    samples = [
        {
            "sequence": index,
            "epoch": 0,
            "source_time_ns": index * 1_000_000,
            "positions": {
                "leader": 0.200000123456789 + index * 1e-8,
                "follower": 0.310000987654321 - index * 1e-8,
            },
        }
        for index in range(1, 205)
    ]
    return run, environment, samples


def test_native_fcl_checks_every_raw_sample_with_independent_measured_follower(
    tmp_path,
):
    run, environment, samples = _fcl_run(tmp_path)
    transport = _FclTransport(lambda count: SimpleNamespace(valid=True, contacts=[]))
    initial = object()
    with run.evidence.case("native_path"):
        run.check_raw_native_path(transport, initial, environment, samples, "probe")
    assert transport.applied == [(initial, environment)]
    assert len(transport.requests) == len(samples) == 204
    for request, sample in zip(transport.requests, samples):
        assert request.group_name == ""
        assert request.robot_state.is_diff is False
        assert request.robot_state.joint_state.name == ["leader", "follower"]
        assert list(request.robot_state.joint_state.position) == [
            sample["positions"]["leader"],
            sample["positions"]["follower"],
        ]
    report = json.loads((tmp_path / "probe-native-fcl.json").read_text())
    assert len(report["checks"]) == 204
    assert report["checks"][-1]["check"]["environment_version"] == environment.version
    journal = [
        json.loads(line)
        for line in (tmp_path / "probe-native-fcl.jsonl").read_text().splitlines()
    ]
    assert journal == report["checks"]
    assert report["budget"]["captured_samples"] == 204
    assert report["budget"]["allowed_colliding_samples"] == 0
    assert report["timings_s"]["validity_service_s"] >= 0
    assert report["timings_s"]["journal_write_s"] >= 0


@pytest.mark.parametrize(
    "failure", ("collision", "service_timeout", "missing_sample_joint")
)
def test_native_fcl_preserves_partial_exact_evidence_on_failure(tmp_path, failure):
    run, environment, samples = _fcl_run(tmp_path)

    def response(count):
        if count == 3:
            rows = (tmp_path / "failed-native-fcl.jsonl").read_text().splitlines()
            assert (
                len(rows) == 2
            )  # Previous exact checks are flushed before completion/failure.
        if count == 3 and failure == "service_timeout":
            raise TimeoutError("actual validity service deadline")
        valid = count != 3 or failure != "collision"
        contacts = (
            []
            if valid
            else [
                SimpleNamespace(
                    contact_body_1="follower_link", contact_body_2="native_obstacle"
                )
            ]
        )
        return SimpleNamespace(valid=valid, contacts=contacts)

    if failure == "missing_sample_joint":
        samples[2]["positions"].pop("follower")
    transport = _FclTransport(response)
    with pytest.raises((AcceptanceFailure, TimeoutError)):
        with run.evidence.case("failed_native_path"):
            run.check_raw_native_path(transport, None, environment, samples, "failed")
    report = json.loads((tmp_path / "failed-native-fcl.json").read_text())
    expected = 3 if failure == "collision" else 2
    assert len(report["checks"]) == expected
    assert (
        report["checks"][0]["raw_positions_rad"][1]
        == samples[0]["positions"]["follower"]
    )
    assert report["error"]["message"]
    journal = [
        json.loads(line)
        for line in (tmp_path / "failed-native-fcl.jsonl").read_text().splitlines()
    ]
    assert journal == report["checks"]
    assert report["last_attempted_native_sample"]["sequence"] == 3
    if failure == "collision":
        assert report["checks"][-1]["check"]["contacts"] == [
            ["follower_link", "native_obstacle"]
        ]
    assert run.evidence.report["checks"]["failed_native_path"]["status"] == "failed"


def test_native_fcl_workload_budget_is_bounded_and_preserves_every_frame_predicate():
    small, large = native_fcl_budget(204), native_fcl_budget(6703)
    assert small["wall_budget_s"] == pytest.approx(20.2)
    assert large["wall_budget_s"] == pytest.approx(345.15)
    assert large["captured_samples"] == 6703
    assert large["per_frame_allowance_s"] == 0.05
    assert large["maximum_service_call_s"] == 5.0
    assert large["allowed_colliding_samples"] == 0
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(AcceptanceFailure, match="positive captured frame count"):
            native_fcl_budget(invalid)


def test_native_fcl_deadline_fails_with_partial_journal_and_service_timing(
    tmp_path, monkeypatch
):
    from lia_sim import validate_robots

    run, environment, samples = _fcl_run(tmp_path)
    clock = SimpleNamespace(value=0.0)
    monkeypatch.setattr(validate_robots.time, "monotonic", lambda: clock.value)
    budget = native_fcl_budget(3)

    def response(count):
        clock.value += budget["wall_budget_s"] + 1.0
        return SimpleNamespace(valid=True, contacts=[])

    transport = _FclTransport(response)
    with pytest.raises(AcceptanceFailure, match="wall deadline"):
        with run.evidence.case("deadline"):
            run.check_raw_native_path(
                transport, None, environment, samples[:3], "deadline"
            )
    report = json.loads((tmp_path / "deadline-native-fcl.json").read_text())
    assert len(report["checks"]) == 1
    assert report["checks"][0]["check"]["valid"] is True
    assert report["timings_s"]["validity_service_s"] == pytest.approx(11.15)
    assert report["timings_s"]["validation_wall_s"] > report["budget"]["wall_budget_s"]
    assert len((tmp_path / "deadline-native-fcl.jsonl").read_text().splitlines()) == 1


def test_moveit_backend_artifacts_survive_a_failed_acceptance_case(tmp_path):
    run = object.__new__(AcceptanceRun)
    run.evidence = Evidence(tmp_path / "evidence", {}, Tolerances())
    artifact = tmp_path / "temporary_backend"
    artifact.mkdir()
    (artifact / "move-group.log").write_text("native backend initialization failure\n")
    planner = SimpleNamespace(
        artifact_dir=artifact,
        backend_version="test-version",
        metadata={"full_body": True},
    )
    run._verifier = planner
    with pytest.raises(AcceptanceFailure, match="planning failed"):
        with run.evidence.case("backend_failed"), run.preserve_verifier():
            raise AcceptanceFailure("planning failed")
    assert (
        tmp_path / "evidence/backends/native-fcl-verifier/move-group.log"
    ).read_text() == "native backend initialization failure\n"
    records = run.evidence.report["checks"]["backend_failed"]["records"]
    assert records[-1]["kind"] == "persistent_backend_artifacts"
    assert records[-1]["data"]["sha256"]["move-group.log"]


def test_cli_curobo_extension_is_explicit_and_preserves_detour_scope(
    tmp_path, monkeypatch
):
    from lia_sim import validate_robots

    captured = {}

    def validate(*args, **kwargs):
        captured.update(kwargs)
        return {"status": "passed"}

    monkeypatch.setattr(validate_robots, "validate", validate)
    assert (
        validate_robots.main(
            [
                "--robot-config",
                str(tmp_path / "instance.yaml"),
                "--sim-output",
                str(tmp_path / "sim"),
                "--output",
                str(tmp_path / "evidence"),
                "--curobo",
                "--detour",
            ]
        )
        == 0
    )
    assert captured["curobo"] is True
    assert captured["detour"] is True and captured["collision"] is True


def _mock_daemon_client(service, *, control):
    from lia_robots.daemon.client import ClientConfig, RobotClient

    description = service.robot.describe()
    return RobotClient(
        ClientConfig(
            service.endpoint,
            description.robot_id,
            description.robot_type,
            control=control,
            heartbeat_interval_s=0.05,
            request_timeout_s=2.0,
        )
    )


def _mock_daemon_robot():
    import uuid
    from lia_robots import load_robot_config
    from lia_robots.mock import MockRobot

    return MockRobot(
        load_robot_config(
            "mock", overrides=["robot_id=native_gate_" + uuid.uuid4().hex]
        )
    )


def test_real_daemon_permission_and_local_device_refusals_preserve_existing_control():
    from lia_robots.daemon import DaemonConfig, RobotDaemon
    from lia_robots.mock import MockRobot
    from lia_robots.core.types import RobotAction, CommandStatus

    robot = _mock_daemon_robot()
    with RobotDaemon(robot, DaemonConfig()) as service:
        with (
            _mock_daemon_client(service, control=True) as controller,
            _mock_daemon_client(service, control=False) as reader,
        ):
            refusal = require_control_refusal(
                _mock_daemon_client(service, control=True)
            )
            assert refusal["type"] == "PermissionError"
            assert is_exclusive_ownership_refusal(PermissionError(refusal["error"]))
            local = require_control_refusal(
                MockRobot(robot.config), device_identities=robot._device_identities()
            )
            assert local["type"] == "RuntimeError" and "already owned" in local["error"]
            result = controller.submit(
                RobotAction(
                    "arm", {"mock_joint1": 0.1}, "rad", duration_s=0.2, timeout_s=2.0
                )
            ).wait(timeout_s=3.0)
            assert result.status == CommandStatus.SUCCEEDED
            assert reader.observe().positions["mock_joint1"] == pytest.approx(0.1)


def test_daemon_start_guard_refusal_retains_exact_submitted_input_and_native_baseline(
    tmp_path,
):
    from lia_robots.daemon import DaemonConfig, RobotDaemon
    from lia_robots.core.types import TimedTrajectory, TrajectoryPoint

    run = object.__new__(AcceptanceRun)
    run.evidence = Evidence(tmp_path, {}, Tolerances())
    native = {
        "sequence": 12,
        "epoch": 0,
        "source_time_ns": 300,
        "positions": {"measured_native": 0.123456789012345},
    }
    run.oracle = SimpleNamespace(native=SimpleNamespace(latest=lambda: native))
    with RobotDaemon(_mock_daemon_robot(), DaemonConfig()) as service:
        with _mock_daemon_client(service, control=True) as controller:
            observed, description = controller.observe(), controller.describe()
            names = description.groups["arm"].joint_names
            full = dict(observed.positions)
            full[names[0]] += 0.25
            trajectory = TimedTrajectory(
                "arm",
                names,
                (
                    TrajectoryPoint(
                        4.0, tuple(observed.positions[name] for name in names)
                    ),
                ),
                "rad",
                {name: observed.positions[name] for name in names},
                observed.source_time_ns,
                observed.clock_id,
                model_version=description.model_ref.version,
                calibration_version=description.calibration_version,
                full_start_positions=full,
            )
            with pytest.raises(ValueError, match="full body start differs"):
                with run.evidence.case("refused_native_start"):
                    run.submit_daemon_trajectory(controller, trajectory)
    report = json.loads((tmp_path / "acceptance.json").read_text())
    records = report["checks"]["refused_native_start"]["records"]
    assert records[0]["kind"] == "submitted_trajectory"
    assert records[0]["data"]["full_start_positions"] == full
    assert records[0]["data"]["start_time_ns"] == observed.source_time_ns
    assert records[1] == {"kind": "native_before_trajectory_submit", "data": native}
    assert report["checks"]["refused_native_start"]["status"] == "failed"


def test_refusal_gate_rejects_real_capacity_disconnect_instead_of_claiming_ownership_denial():
    from lia_robots.daemon import DaemonConfig, RobotDaemon
    from lia_robots.core.types import NotConnectedError

    with RobotDaemon(_mock_daemon_robot(), DaemonConfig(max_clients=1)) as service:
        with _mock_daemon_client(service, control=False) as reader:
            with pytest.raises(NotConnectedError):
                require_control_refusal(_mock_daemon_client(service, control=True))
            reader.observe()


def test_refusal_gate_fails_an_actual_unexpected_claim_and_releases_its_own_session():
    from lia_robots.daemon import DaemonConfig, RobotDaemon

    with RobotDaemon(_mock_daemon_robot(), DaemonConfig()) as service:
        with pytest.raises(
            AcceptanceFailure, match="contender acquired exclusive control"
        ):
            require_control_refusal(_mock_daemon_client(service, control=True))
        with _mock_daemon_client(service, control=True) as replacement:
            replacement.observe()


@pytest.mark.parametrize(
    "error",
    (
        RuntimeError(
            "exclusive control is already owned; an unconfirmed stop retains control"
        ),
        PermissionError("authentication required"),
        PermissionError(
            "daemon owner is closing; control requires confirmed native stop"
        ),
        PermissionError("exclusive control is already owned by an unrelated service"),
    ),
)
def test_reconnect_retries_only_typed_exclusive_ownership_reason(error):
    assert is_exclusive_ownership_refusal(error) is False


def test_daemon_only_cli_reports_separate_scope_and_explicit_exclusions(
    tmp_path, monkeypatch
):
    from lia_sim import validate_robots

    captured = {}

    def validate(*args, **kwargs):
        captured.update(kwargs)
        return {"status": "passed"}

    monkeypatch.setattr(validate_robots, "validate", validate)
    assert (
        validate_robots.main(
            [
                "--robot-config",
                str(tmp_path / "instance.yaml"),
                "--sim-output",
                str(tmp_path / "sim"),
                "--output",
                str(tmp_path / "diagnostic"),
                "--daemon-only",
            ]
        )
        == 0
    )
    assert captured["daemon_only"] is True and captured["probe"] is False
    assert captured["cameras"] is True and captured["inspect"] is True
    selected = acceptance_selection(daemon_only=True)
    assert selected["scope"] == "native_daemon_diagnostic"
    assert "forward/moving-reference arm IK" in selected["excluded_checks"]
    assert "Inspect native evaluation" in selected["excluded_checks"]
    assert "RGB" not in selected["excluded_checks"]
    assert "Inspect native and daemon" not in selected["excluded_checks"]


@pytest.mark.parametrize(
    "extra", ({"probe": True}, {"collision": True}, {"detour": True}, {"curobo": True})
)
def test_daemon_diagnostic_rejects_unperformed_extra_checks_before_native_start(extra):
    with pytest.raises(ValueError, match="cannot request probe or collision/planner"):
        acceptance_selection(daemon_only=True, **extra)


@pytest.mark.parametrize(
    "message",
    [
        _joint_message(100, ("axis", "axis"), (0, 0)),
        _joint_message(100, ("axis", "other"), (0,)),
        _joint_message(100, values=(math.nan,)),
    ],
)
def test_malformed_native_feedback_fails_instead_of_disappearing(tmp_path, message):
    feedback = NativeFeedback(tmp_path / "native.jsonl")
    feedback.receive(message)
    with pytest.raises(AcceptanceFailure, match="native feedback"):
        feedback.latest(timeout_s=0.001)
    feedback.close()


def test_mimic_validation_uses_actual_native_mimic_angles():
    relation = {"tip": {"joint": "base", "multiplier": 0.5, "offset": 0.01}}
    assert check_mimics(relation, {"base": 0.4, "tip": 0.21}, 0.001)[
        "tip"
    ] == pytest.approx(0)
    with pytest.raises(AcceptanceFailure, match="tip"):
        check_mimics(relation, {"base": 0.4, "tip": 0.3}, 0.001)
    with pytest.raises(AcceptanceFailure, match="missing"):
        check_mimics(relation, {"base": 0.4}, 0.001)


def test_evidence_keeps_partial_failures_and_tolerances(tmp_path):
    evidence = Evidence(tmp_path, {"robot_type": "probe"}, Tolerances())
    with pytest.raises(AcceptanceFailure):
        with evidence.case("failed_fk", required=True):
            evidence.record("native_measurement", {"error": 0.1})
            raise AcceptanceFailure("tip differs")
    report = json.loads((tmp_path / "acceptance.json").read_text())
    assert report["checks"]["failed_fk"]["status"] == "failed"
    assert report["checks"]["failed_fk"]["error"] == "tip differs"
    assert report["tolerances"]["fk_translation_m"] > 0
    assert evidence.finish(["failed_fk", "missing_case"])["status"] == "failed"
    assert "missing_case" in evidence.report["missing_checks"]


def test_default_tolerances_are_predeclared_and_cannot_be_loosened_from_measurements():
    tolerance = Tolerances()
    assert tolerance.fk_translation_m == 0.0002
    assert tolerance.fk_rotation_rad == 0.002
    assert tolerance.native_joint_rad == 0.03
    assert tolerance.mimic_rad == 0.01
    assert tolerance.tracking_joint_rad == 0.04


def test_tracking_uses_controller_quintic_and_includes_start_segment():
    from lia_robots.core.types import TimedTrajectory, TrajectoryPoint

    trajectory = TimedTrajectory(
        "arm",
        ("axis",),
        (TrajectoryPoint(1.0, (1.0,)),),
        "rad",
        {"axis": 0.0},
        100,
        "sim",
    )
    samples = [
        {
            "sequence": index,
            "source_time_ns": 100 + int(t * 1e9),
            "positions": {"axis": 10 * t**3 - 15 * t**4 + 6 * t**5},
        }
        for index, t in enumerate((0.25, 0.5, 0.75), 1)
    ]
    result = tracking_errors(trajectory, samples, 100)
    assert max(record["errors_rad"]["axis"] for record in result) < 1e-12
    assert result[0]["expected_rad"]["axis"] == pytest.approx(0.103515625)
    with pytest.raises(AcceptanceFailure, match="at least three"):
        tracking_errors(trajectory, samples[:1], 100)


def test_native_g20_state_preserves_fractional_counts_separate_from_device_rounding():
    from lia_robots import load_robot_config
    from lia_sim.robots import robot_class, load_robot_model, load_device_protocol

    model = load_robot_model("franka_lsharpa_rg20")
    protocol = load_device_protocol("franka_lsharpa_rg20", model)
    robot = robot_class("franka_lsharpa_rg20")(load_robot_config("franka_lsharpa_rg20"))
    native = {joint["name"]: joint["initial"] for joint in model["joints"]}
    codec = protocol.hand_protocols["right_hand"]
    zero, maximum = codec.angles([0.0] * 20), codec.angles([255.0] * 20)
    for name, a, b in zip(
        protocol.hand_names["right_hand"], zero, maximum, strict=True
    ):
        native[name] = a + 80.25 / 255 * (b - a)
    raw, steps = public_state_from_native(robot.describe(), protocol, native)
    rounded, _ = public_state_from_native(
        robot.describe(), protocol, native, rounded=True
    )
    for name in robot.describe().groups["right_hand"].joint_names:
        assert raw[name] == pytest.approx(80.25)
        assert rounded[name] == 80
    assert min(steps.values()) > 0
    native.pop(protocol.hand_names["right_hand"][0])
    with pytest.raises(AcceptanceFailure, match="Missing native joint"):
        public_state_from_native(robot.describe(), protocol, native)


def _daemon_hand_hold_run(tmp_path, kind, *, failure=None):
    from lia_robots import load_robot_config
    from lia_robots.models import load_model
    from lia_sim.robots import robot_class, load_robot_model, load_device_protocol

    source = load_robot_model(kind)
    body = robot_class(kind)(load_robot_config(kind))
    run = object.__new__(AcceptanceRun)
    run.description, run.model = body.describe(), load_model(body.describe().model_ref)
    run.protocol = load_device_protocol(kind, source)
    raw = {joint["name"]: joint["initial"] for joint in source["joints"]}
    public, _ = public_state_from_native(
        run.description, run.protocol, raw, rounded=True
    )
    run.robot = SimpleNamespace(
        observe=lambda: SimpleNamespace(positions=dict(public), source_time_ns=100)
    )
    run.evidence, run.tolerance = Evidence(tmp_path, {}, Tolerances()), Tolerances()
    events = []

    def submit(group, positions):
        events.append(("submit", group, dict(positions)))
        if failure == "command":
            raise AcceptanceFailure("measured hand command failed")
        names = run.description.groups[group].joint_names
        native_names = run.protocol.hand_names[group]
        if run.description.groups[group].unit == "count":
            codec = run.protocol.hand_protocols[group]
            first, last = codec.angles([0.0] * 20), codec.angles([255.0] * 20)
            for name, native, low, high in zip(
                names, native_names, first, last, strict=True
            ):
                raw[native] = low + positions[name] * (high - low) / 255
        else:
            raw.update(
                {
                    native: positions[name]
                    for name, native in zip(names, native_names, strict=True)
                }
            )

    def snapshot(name):
        events.append(("settled_snapshot", name))
        if failure == "settling":
            raise AcceptanceFailure("native settling wall deadline")
        positions = dict(raw)
        if failure in ("count_boundary", "wrong_count", "nonfinite"):
            joint = "right_g20_index_mcp_roll"
            positions[joint] = (
                0.0
                if failure == "count_boundary"
                else (-abs(positions[joint]) if failure == "wrong_count" else math.nan)
            )
        elif failure == "rad_drift":
            positions[run.protocol.hand_names["left_hand"][0]] += 0.04
        elif failure == "missing_joint":
            positions.pop(run.protocol.hand_names["right_hand"][0])
        return {
            "artifact": str(tmp_path / "held-native.json"),
            "native_joint_sample": {
                "sequence": 5,
                "epoch": 0,
                "source_time_ns": 500,
                "positions": positions,
            },
        }

    run.submit_positions, run.snapshot = submit, snapshot
    return run, events, public


@pytest.mark.parametrize(
    "kind", ("franka_lsharpa_rg20", "franka_sharpa", "franka_wuji")
)
def test_daemon_hand_hold_commands_both_complete_groups_then_measures_native_state(
    tmp_path, kind
):
    run, events, public = _daemon_hand_hold_run(tmp_path, kind)
    with run.evidence.case("held_hands"):
        run.hold_daemon_hands()
    assert [event[:2] for event in events] == [
        ("submit", "left_hand"),
        ("submit", "right_hand"),
        ("settled_snapshot", "daemon-held-hands"),
    ]
    for event in events[:2]:
        names = run.description.groups[event[1]].joint_names
        assert event[2] == {name: public[name] for name in names}
    record = run.evidence.report["checks"]["held_hands"]["records"][-1]
    assert record["kind"] == "native_daemon_hand_hold"
    assert set(record["data"]["targets"]) == {"left_hand", "right_hand"}
    assert record["data"]["native_float_margin_rad"] == Tolerances().native_limit_rad
    if kind == "franka_lsharpa_rg20":
        margins = record["data"]["count_bin_margin_rad"]
        assert (
            len(margins) == 16 and min(margins.values()) > Tolerances().native_limit_rad
        )


@pytest.mark.parametrize(
    "failure",
    (
        "command",
        "settling",
        "count_boundary",
        "wrong_count",
        "nonfinite",
        "rad_drift",
        "missing_joint",
    ),
)
def test_daemon_hand_hold_rejects_missing_failed_drifting_or_count_boundary_state(
    tmp_path, failure
):
    run, events, _ = _daemon_hand_hold_run(
        tmp_path, "franka_lsharpa_rg20", failure=failure
    )
    with pytest.raises(AcceptanceFailure):
        with run.evidence.case("held_hands"):
            run.hold_daemon_hands()
    assert run.evidence.report["checks"]["held_hands"]["status"] == "failed"
    if failure == "command":
        assert len(events) == 1 and events[0][0] == "submit"


def test_quantization_bound_propagates_mimic_and_accepts_measured_mimic_budget(
    tmp_path,
):
    source = tmp_path / "mimic.urdf"
    source.write_text("""<robot name="mimic"><link name="root"/><link name="base"/>
    <link name="middle"/><link name="tip"/>
    <joint name="base_control" type="revolute"><parent link="root"/><child link="base"/>
      <origin xyz="0 0 0"/></joint>
    <joint name="mimic" type="revolute"><parent link="base"/><child link="middle"/>
      <origin xyz=".1 0 0"/><mimic joint="base_control" multiplier=".5"/></joint>
    <joint name="end" type="fixed"><parent link="middle"/><child link="tip"/>
      <origin xyz=".1 0 0"/></joint></robot>""")
    assert quantization_bounds(source, "tip", {"base_control": 0.01}) == pytest.approx(
        (0.0025, 0.015)
    )
    assert quantization_bounds(source, "tip", {"mimic": 0.02}) == pytest.approx(
        (0.002, 0.02)
    )


def test_mimic_angle_is_measured_from_native_bodies_instead_of_generated(tmp_path):
    from scipy.spatial.transform import Rotation

    source = tmp_path / "mimic.urdf"
    source.write_text("""<robot name="mimic"><link name="root"/><link name="base"/><link name="tip"/>
    <joint name="control" type="revolute"><parent link="root"/><child link="base"/>
      <axis xyz="0 0 1"/></joint>
    <joint name="mimic" type="revolute"><parent link="base"/><child link="tip"/>
      <axis xyz="0 0 1"/><mimic joint="control" multiplier=".5"/></joint></robot>""")
    mapping = source_frame_mapping(
        source,
        np.eye(4),
        {name: ("/Robot/" + name, np.eye(4)) for name in ("root", "base", "tip")},
    )
    import hashlib

    frames = {
        "links": mapping,
        "robot_prim": "/Robot",
        "source_urdf_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    oracle = FrozenOracle(None, None, frames, source, tmp_path)

    def measured(angle):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_rotvec([0, 0, angle]).as_matrix()
        return pose_dict(matrix)

    snapshot = {
        "native_joint_sample": {"positions": {"control": 0.4}},
        "world_from_source_links": {
            "root": measured(0),
            "base": measured(0.4),
            "tip": measured(0.7),
        },
    }
    angles, _ = oracle.native_angles(snapshot)
    assert angles["mimic"] == pytest.approx(0.3)  # mimic equation would fabricate .2
    with pytest.raises(AcceptanceFailure, match="mimic"):
        check_mimics({"mimic": {"joint": "control", "multiplier": 0.5}}, angles, 0.01)
    frames["source_urdf_sha256"] = "foreign-import"
    with pytest.raises(AcceptanceFailure, match="different"):
        FrozenOracle(None, None, frames, source, tmp_path)


@pytest.mark.parametrize(
    "kind,expected_links,expected_moving",
    [
        ("franka_lsharpa_rg20", 103, 57),
        ("franka_sharpa", 116, 58),
        ("franka_wuji", 108, 54),
    ],
)
def test_all_assembly_source_links_and_hand_controls_have_native_mapping(
    kind, expected_links, expected_moving
):
    from lia_robots import load_robot_config
    from lia_robots.models import load_model
    from lia_sim.robots import robot_class, load_robot_model

    source = load_robot_model(kind)
    robot = robot_class(kind)(load_robot_config(kind))
    offline = load_model(robot.describe().model_ref)
    validate_model_correspondence(source["robot_path"], offline)
    imported = {
        name: ("/Robot/" + name, matrix)
        for name, matrix in urdf_zero_frames(source["robot_path"]).items()
    }
    frames = source_frame_mapping(source["robot_path"], np.eye(4), imported)
    assert len(frames) == expected_links
    assert len(offline.moving_joints) == expected_moving
    assert set(frames) == set(offline.frames)
    assert set(arm_task_frames(robot.describe(), offline)) == {"left_arm", "right_arm"}
    import xml.etree.ElementTree as ET

    tree = ET.parse(source["robot_path"]).getroot()
    parents = {
        joint.find("child").get("link"): (joint.find("parent").get("link"), joint)
        for joint in tree.findall("joint")
    }
    collisions = {
        link.get("name")
        for link in tree.findall("link")
        if link.find("collision") is not None
    }
    for group in ("left_hand", "right_hand"):
        native_controls = {
            offline.public_joint_map[name]
            for name in robot.describe().groups[group].joint_names
        }
        assert {offline.joints[name].child for name in native_controls} <= frames.keys()
        link = native_hand_collision_link(
            offline, robot.describe(), parents, collisions, group
        )
        assert link in collisions
        with pytest.raises(AcceptanceFailure, match="below its arm TCP"):
            native_hand_collision_link(
                offline,
                robot.describe(),
                parents,
                set(offline.tcp_frames.values()),
                group,
            )


def test_arm_acceptance_rejects_advertised_hand_ik_without_dropping_joint_group():
    from dataclasses import replace
    from lia_robots import load_robot_config
    from lia_robots.models import load_model
    from lia_robots.core.types import KinematicChainSpec
    from lia_sim.robots import robot_class

    robot = robot_class("franka_lsharpa_rg20")(load_robot_config("franka_lsharpa_rg20"))
    description = robot.describe()
    model = load_model(description.model_ref)
    hand = KinematicChainSpec(
        "left_hand",
        "left_hand",
        "source_hand_frame",
        description.groups["left_hand"].joint_names,
        ("position",),
    )
    with pytest.raises(AcceptanceFailure, match="only the two complete arm IK chains"):
        arm_task_frames(
            replace(
                description, kinematic_chains=(*description.kinematic_chains, hand)
            ),
            model,
        )
    with pytest.raises(AcceptanceFailure, match="independent hand joint groups"):
        arm_task_frames(
            replace(
                description,
                groups={
                    name: value
                    for name, value in description.groups.items()
                    if name != "right_hand"
                },
            ),
            model,
        )


def test_native_source_correspondence_rejects_foreign_geometry_frames(tmp_path):
    from lia_robots import load_robot_config
    from lia_robots.models import load_model
    from lia_sim.robots import robot_class, load_robot_model

    robot = robot_class("franka_wuji")(load_robot_config("franka_wuji"))
    model = load_model(robot.describe().model_ref)
    source = load_robot_model("franka_wuji")
    import xml.etree.ElementTree as ET

    tree = ET.parse(source["robot_path"])
    tree.getroot().find("joint[@name='left_fr3v2_joint1']/origin").set("xyz", "0 0 .4")
    foreign = tmp_path / "foreign.urdf"
    tree.write(foreign)
    with pytest.raises(AcceptanceFailure, match="source frame differs"):
        validate_model_correspondence(foreign, model)


def test_cli_startup_failure_preserves_actual_failure_artifact(tmp_path):
    from lia_sim.validate_robots import main

    output = tmp_path / "acceptance"
    result = main(
        [
            "--robot-config",
            str(tmp_path / "missing-instance.yaml"),
            "--sim-output",
            str(tmp_path / "missing-simulator"),
            "--output",
            str(output),
        ]
    )
    assert result == 1
    evidence = json.loads((output / "acceptance.json").read_text())
    assert evidence["status"] == "failed"
    assert evidence["error_type"] == "FileNotFoundError"
    assert "missing-instance.yaml" in evidence["error"]


def test_manifest_preserves_exact_authored_native_physics_and_hashes(tmp_path):
    import hashlib
    import os
    from lia_robots import load_robot_config
    from lia_sim.robots import robot_class
    from lia_sim.validate_robots import acceptance_manifest

    robot = robot_class("franka_lsharpa_rg20")(load_robot_config("franka_lsharpa_rg20"))
    description = robot.describe()
    runtime = {
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
        "robots": [
            {"robot_type": description.robot_type, "robot_id": description.robot_id}
        ],
    }
    (tmp_path / "runtime.json").write_text(json.dumps(runtime))
    instance = tmp_path / "instance.yaml"
    instance.write_text("name: franka_lsharpa_rg20\n")
    folder = tmp_path / "robots" / description.robot_id
    folder.mkdir(parents=True)
    physics = {
        "mimics": {
            "follower": {
                "native_compliance": {
                    "natural_frequency_per_s": 120.0,
                    "damping_ratio": 1.2,
                }
            }
        }
    }
    scene = folder / "scene.json"
    scene.write_text(json.dumps(physics))
    authored = folder / "scene.usda"
    authored.write_text("#usda 1.0\n")
    result = acceptance_manifest(instance, tmp_path, description, {})
    assert result["native_physics"] == physics
    assert (
        result["native_physics_sha256"]
        == hashlib.sha256(scene.read_bytes()).hexdigest()
    )
    assert (
        result["native_authored_usd_sha256"]
        == hashlib.sha256(authored.read_bytes()).hexdigest()
    )
    scene.unlink()
    with pytest.raises(AcceptanceFailure, match="native physics"):
        acceptance_manifest(instance, tmp_path, description, {})


def test_frozen_alignment_accepts_only_float_precision_and_rejects_moving_state():
    raw = {"axis": 0.4}
    assert validate_frozen_joint_alignment(raw, {"axis": 0.4000002}, 1e-6)[
        "axis"
    ] == pytest.approx(2e-7)
    assert raw == {"axis": 0.4}
    with pytest.raises(AcceptanceFailure, match="differs"):
        validate_frozen_joint_alignment(raw, {"axis": 0.4001}, 1e-6)
    with pytest.raises(AcceptanceFailure, match="missing"):
        validate_frozen_joint_alignment(raw, {}, 1e-6)


def test_frozen_oracle_uses_coherent_physics_state_when_playback_clock_is_ahead(
    tmp_path,
):
    from scipy.spatial.transform import Rotation

    source = _source(tmp_path)
    frames = source_frame_mapping(
        source,
        np.eye(4),
        {
            name: ("/Robot/" + name, matrix)
            for name, matrix in urdf_zero_frames(source).items()
        },
    )
    import hashlib

    evidence = {
        "links": frames,
        "robot_prim": "/Robot",
        "source_urdf_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    measured = np.eye(4)
    measured[:3, :3] = Rotation.from_rotvec([0, 0, 0.2]).as_matrix()
    measured[0, 3] = 1
    fixed = measured.copy()
    fixed[:3, 3] += measured[:3, :3] @ [0, 0.2, 0]
    native = NativeFeedback(tmp_path / "joints.jsonl")
    native.receive(_joint_message(1_950_000_000, values=(0.2,)))
    native.clock_time_ns = 2_000_000_000

    class Control:
        def __init__(self):
            self.states = []

        def set_state(self, state):
            self.states.append(state)

        def step(self, steps):
            native.receive(_joint_message(1_966_666_667, values=(0.2,)))

        def entity_state(self, path):
            name = path.rsplit("/", 1)[-1]
            matrix = {"root": np.eye(4), "moving": measured, "fixed": fixed}[name]
            pose = pose_dict(matrix)
            return SimpleNamespace(
                header=SimpleNamespace(
                    stamp=SimpleNamespace(sec=0, nanosec=0), frame_id=name
                ),
                pose=SimpleNamespace(
                    position=SimpleNamespace(
                        **dict(zip(("x", "y", "z"), pose["translation_m"]))
                    ),
                    orientation=SimpleNamespace(
                        **dict(zip(("x", "y", "z", "w"), pose["quaternion_xyzw"]))
                    ),
                ),
            )

    control = Control()
    try:
        snapshot = FrozenOracle(control, native, evidence, source, tmp_path).snapshot(
            "coherent"
        )
        assert snapshot["source_time_ns"] == 1_966_666_667
        assert snapshot["time_alignment"]["playback_clock_ns"] == 2_000_000_000
        assert snapshot["native_joint_sample"]["positions"]["axis"] == 0.2
        assert (
            snapshot["time_alignment"]["native_joint_to_frozen_body_errors_rad"]["axis"]
            < 1e-6
        )
        assert (
            snapshot["time_alignment"]["raw_joint_values_and_timestamps_modified"]
            is False
        )
        assert (
            len(control.states) == 2
        )  # paused then resumed even on a failed measurement
    finally:
        native.close()


def test_configuration_setup_keeps_measured_limit_projection_inside_evidence_case(
    tmp_path,
):
    runner = object.__new__(AcceptanceRun)
    runner.evidence = Evidence(tmp_path, {}, Tolerances())
    runner.required = []
    runner.snapshots = []
    groups = ("left_arm", "right_arm", "left_hand", "right_hand")
    positions = {group + "_axis": 0.1 for group in groups}
    runner.description = SimpleNamespace(
        groups={
            group: SimpleNamespace(joint_names=(group + "_axis",), unit="rad")
            for group in groups
        },
        joints=tuple(
            SimpleNamespace(name=name, lower=-1, upper=1) for name in positions
        ),
    )
    runner.oracle = SimpleNamespace(links=("root",))
    runner.required_frames = {group: {"root"} for group in groups}
    runner.seen = runner.required_frames
    runner.snapshot = lambda name: {
        "name": name,
        "world_from_source_links": {"root": {}},
    }
    runner.fk = (
        lambda snapshot: None
    )  # This test verifies evidence ownership, not physical FK.
    runner.check_home = lambda snapshot: None
    runner.submit_positions = lambda group, target: None

    def measured_configuration(snapshot, *, rounded=False):
        runner.evidence.record(
            "measured_limit_projection", {"snapshot": snapshot["name"]}
        )
        return SimpleNamespace(positions=positions)

    runner.configuration = measured_configuration
    runner.configurations()
    assert runner.evidence.report["checks"]["fk_home"]["status"] == "passed"
    assert (
        runner.evidence.report["checks"]["fk_home"]["records"][0]["kind"]
        == "measured_limit_projection"
    )


def test_count_configurations_are_two_distinct_native_seed_candidates(tmp_path):
    runner = object.__new__(AcceptanceRun)
    runner.evidence, runner.required, runner.snapshots = (
        Evidence(tmp_path, {}, Tolerances()),
        [],
        [],
    )
    groups = ("left_arm", "right_arm", "left_hand", "right_hand")
    positions = {
        group + "_axis": (255.0 if group == "right_hand" else 0.1) for group in groups
    }
    runner.description = SimpleNamespace(
        groups={
            group: SimpleNamespace(
                joint_names=(group + "_axis",),
                unit="count" if group == "right_hand" else "rad",
            )
            for group in groups
        },
        joints=tuple(
            SimpleNamespace(
                name=name,
                lower=0 if name.startswith("right_hand") else -1,
                upper=255 if name.startswith("right_hand") else 1,
            )
            for name in positions
        ),
    )
    runner.oracle, runner.required_frames = (
        SimpleNamespace(links=("root",)),
        {g: {"root"} for g in groups},
    )
    runner.seen = runner.required_frames
    runner.snapshot = lambda name: {"world_from_source_links": {"root": {}}}
    runner.configuration = lambda *args, **kwargs: SimpleNamespace(positions=positions)
    runner.check_home, runner.fk = lambda snapshot: None, lambda snapshot: None
    targets = []
    runner.submit_positions = (
        lambda group, target: targets.append(target["right_hand_axis"])
        if group == "right_hand"
        else None
    )
    runner.configurations()
    assert targets == [220.0, 200.0]
    assert len(set([positions["right_hand_axis"], *targets])) == 3


@pytest.mark.parametrize(
    "robot_fails,verifier_fails",
    [(False, False), (True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("case_fails", [False, True])
def test_validate_cleanup_attempts_both_owners_and_preserves_evidence(
    tmp_path, monkeypatch, robot_fails, verifier_fails, case_fails
):
    from contextlib import nullcontext
    import hashlib
    import lia_sim.control as control
    import lia_sim.robots as robots
    import lia_sim.validate_robots as validation

    events = []
    output = tmp_path / "acceptance"
    instance = tmp_path / "instance.yaml"
    instance.write_text("name: franka_wuji\nconnection:\n  use_sim_time: true\n")
    frame_folder = tmp_path / "simulator" / "robots" / "franka_wuji"
    frame_folder.mkdir(parents=True)
    (frame_folder / "native-frames.json").write_text("{}")
    payload = b'{"solver_request":"retained"}\n'

    class Robot:
        def __init__(self, config, *, planning_output):
            assert planning_output == output / "backends" / "actual"
            self.artifact = planning_output / "curobo" / "request.json"
            self.artifact.parent.mkdir(parents=True)
            self.artifact.write_bytes(payload)

        def describe(self):
            return SimpleNamespace(robot_type="franka_wuji")

        def __enter__(self):
            return self

        def close(self):
            events.append("robot close")
            if robot_fails:
                raise RuntimeError("robot teardown failed")

    class Verifier:
        def close(self):
            events.append("verifier close")
            if verifier_fails:
                raise RuntimeError("verifier teardown failed")

    class Runner(AcceptanceRun):
        def __init__(self, robot, protocol, oracle, evidence, tolerances):
            self.evidence, self.required = evidence, []
            self._verifier = Verifier()

        def daemon(self, seed, *, inspect):
            with self.case("synthetic execution"):
                self.evidence.record("completed observation", {"source_time_ns": 123})
                if case_fails:
                    raise RuntimeError("execution failed")

    def receive_without_ros(native):
        native.receive(_joint_message(123, values=(0.2,)))
        return native

    monkeypatch.setattr(control, "SceneControl", lambda **kwargs: nullcontext(None))
    monkeypatch.setattr(robots, "robot_class", lambda name: Robot)
    monkeypatch.setattr(
        robots, "load_robot_model", lambda name: {"robot_path": "unused"}
    )
    monkeypatch.setattr(robots, "load_device_protocol", lambda *args: None)
    monkeypatch.setattr(validation, "acceptance_manifest", lambda *args: {})
    monkeypatch.setattr(validation, "FrozenOracle", lambda *args: None)
    monkeypatch.setattr(validation, "AcceptanceRun", Runner)
    monkeypatch.setattr(NativeFeedback, "__enter__", receive_without_ros)

    if robot_fails or verifier_fails or case_fails:
        with pytest.raises(RuntimeError, match="failed"):
            validation.validate(
                instance,
                tmp_path / "simulator",
                output,
                daemon_only=True,
                cameras=False,
                inspect=False,
            )
    else:
        assert (
            validation.validate(
                instance,
                tmp_path / "simulator",
                output,
                daemon_only=True,
                cameras=False,
                inspect=False,
            )["status"]
            == "passed"
        )
    assert "robot close" in events and "verifier close" in events
    assert events.index("robot close") < events.index("verifier close")
    evidence = json.loads((output / "acceptance.json").read_text())
    assert evidence["status"] == (
        "failed" if robot_fails or verifier_fails or case_fails else "passed"
    )
    assert evidence["checks"]["synthetic execution"]["records"][0]["data"] == {
        "source_time_ns": 123
    }
    assert evidence["planner_artifacts"]["directory"] == str(
        (output / "backends" / "actual").resolve()
    )
    assert evidence["planner_artifacts"]["sha256"] == {
        "curobo/request.json": hashlib.sha256(payload).hexdigest()
    }
    journal = output / "native-joints.jsonl"
    assert evidence["native_samples"] == 1
    assert (
        evidence["native_sample_journal"]["captured_prefix_sha256"]
        == hashlib.sha256(journal.read_bytes()).hexdigest()
    )
    assert json.loads(journal.read_text())["source_time_ns"] == 123


@pytest.mark.parametrize(
    "robot_name", ["franka_lsharpa_rg20", "franka_sharpa", "franka_wuji"]
)
@pytest.mark.parametrize("backend", ["moveit", "curobo"])
@pytest.mark.parametrize("plan_fails", [False, True])
def test_actual_planner_output_survives_robot_close(
    tmp_path, monkeypatch, robot_name, backend, plan_fails
):
    from lia_robots import FKRequest, Pose, load_robot_config
    from lia_robots.planning import EnvironmentSnapshot, PlanRequest
    from lia_robots.planning import curobo, moveit
    from lia_sim.robots import robot_class

    output = tmp_path / "actual"
    robot = robot_class(robot_name)(
        load_robot_config(robot_name), planning_output=output
    )
    state = robot.configuration(
        {spec.name: (spec.lower + spec.upper) / 2 for spec in robot.describe().joints}
    )
    model = robot.kinematics.model
    frame = model.tcp_frames["left_arm"]
    target = robot.fk(FKRequest(state, (frame,), model.root_frame)).poses[frame]
    environment = EnvironmentSnapshot(
        "cell", "v1", model.root_frame, Pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), ()
    )
    request = PlanRequest(
        state,
        "left_arm",
        frame,
        target,
        model.root_frame,
        environment,
        1,
        "saved",
        backend=backend,
    )

    def start_without_ros(planner, timeout):
        (planner.artifact_dir / "parameters.json").write_text(
            json.dumps(planner.parameters)
        )

    class CPUExport:
        def __init__(self, context, directory):
            directory.mkdir(parents=True)
            (directory / "mapping.json").write_text(
                json.dumps({"model": context.description.model_ref.version})
            )
            self.metadata = {"spheres_sha256": "synthetic-cpu-export"}

    def solve_without_process(planner, value):
        assert value is request
        assert planner.computation is robot.planning_context
        (planner.artifact_dir / "request.json").write_text('{"request":"saved"}')
        (planner.artifact_dir / "solver.log").write_text("solver boundary reached")
        if plan_fails:
            raise RuntimeError("solver failed")
        (planner.artifact_dir / "response.json").write_text('{"response":"saved"}')
        return "computed"

    monkeypatch.setattr(moveit.MoveItPlanner, "_start", start_without_ros)
    monkeypatch.setattr(curobo, "CuroboModel", CPUExport)
    planner_type = moveit.MoveItPlanner if backend == "moveit" else curobo.CuroboPlanner
    monkeypatch.setattr(planner_type, "plan", solve_without_process)
    try:
        if plan_fails:
            with pytest.raises(RuntimeError, match="solver failed"):
                robot.plan(request)
        else:
            assert robot.plan(request) == "computed"
        artifacts = {
            path.relative_to(output): path.read_bytes()
            for path in output.rglob("*")
            if path.is_file()
        }
        assert Path(backend, "request.json") in artifacts
        assert Path(backend, "solver.log") in artifacts
        assert (Path(backend, "response.json") in artifacts) is not plan_fails
        assert (
            Path(
                backend,
                "model/mapping.json" if backend == "curobo" else "parameters.json",
            )
            in artifacts
        )
    finally:
        robot.close()
    assert {
        path.relative_to(output): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    } == artifacts


@pytest.mark.parametrize("duplicate_body", [False, True])
def test_native_frame_export_distinguishes_fixed_link_from_same_named_visual(
    tmp_path, monkeypatch, duplicate_body
):
    import sys
    from lia_sim.validate_robots import export_native_frames

    source = tmp_path / "source.urdf"
    source.write_text("""<robot name="probe"><link name="base_link"/><link name="base"/>
      <joint name="base_fixed" type="fixed"><parent link="base_link"/>
        <child link="base"/><origin xyz="0 0 .2"/></joint></robot>""")

    class Prim:
        def __init__(self, path, rigid=False):
            self.path, self.rigid = path, rigid

        def GetPath(self):
            return self.path

        def GetName(self):
            return self.path.rsplit("/", 1)[-1]

        def GetParent(self):
            return Prim(self.path.rsplit("/", 1)[0])

        def HasAPI(self, api):
            return self.rigid

        def IsA(self, schema):
            return False

    prims = [
        Prim("/Robot/Geometry/base_link"),
        Prim("/Robot/Geometry/base_link/base", duplicate_body),
        Prim("/Robot/Geometry/base_link/base_link_inertia/base", duplicate_body),
    ]
    markers = {}

    def define(stage, path):
        return SimpleNamespace(
            AddTransformOp=lambda: SimpleNamespace(
                Set=lambda matrix: markers.update({path: matrix})
            )
        )

    monkeypatch.setitem(
        sys.modules,
        "pxr",
        SimpleNamespace(
            Gf=SimpleNamespace(Matrix4d=lambda matrix: matrix),
            UsdGeom=SimpleNamespace(
                Xformable=lambda prim: True,
                XformCache=lambda: SimpleNamespace(
                    GetLocalToWorldTransform=lambda prim: np.eye(4)
                ),
                Xform=SimpleNamespace(Define=define),
            ),
            UsdPhysics=SimpleNamespace(RigidBodyAPI=object(), Joint=object()),
        ),
    )
    stage = SimpleNamespace(Traverse=lambda: prims, GetPrimAtPath=Prim)
    if duplicate_body:
        with pytest.raises(
            AcceptanceFailure, match="Ambiguous imported source link base"
        ):
            export_native_frames(stage, source, "/Robot", tmp_path)
    else:
        evidence = export_native_frames(stage, source, "/Robot", tmp_path)
        assert (
            evidence["links"]["base"]["native_prim"] == "/Robot/Geometry/base_link/base"
        )
        marker = evidence["links"]["base"]["marker_prim"]
        assert np.array(markers[marker]).T[2, 3] == pytest.approx(0.2)

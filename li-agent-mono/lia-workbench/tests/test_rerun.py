import numpy as np
import pytest
import rerun as rr
from rerun.chunk import RrdReader

from lia_workbench.record import Record
from lia_workbench.integrations.rerun import RecordMapper


def rows(path):
    result = {}
    for chunk in RrdReader(path).stream():
        result.setdefault(chunk.entity_path, []).extend(
            chunk.to_record_batch().to_pylist()
        )
    return result


def test_step_mapping_preserves_association_and_independent_source_times(tmp_path):
    path = tmp_path / "view.rrd"
    recording = rr.RecordingStream("test", recording_id="run-1")
    recording.save(path)
    mapper = RecordMapper(recording)
    mapper.log(Record({"event": "experiment_setup", "joint_names": ["hinge"]}, 0, 100))
    mapper.log(
        Record(
            {
                "event": "step",
                "action": np.array([0.6]),
                "observation": {
                    "state": {"joint_pos": np.array([0.5])},
                    "state_time": 2.0,
                    "images": {"cam0": np.zeros((16, 16, 3), np.uint8)},
                    "image_times": {"cam0": 1.9},
                    "extra": {"clock_id": "sim"},
                },
            },
            1,
            200,
            step=7,
        )
    )
    mapper.log(
        Record({"event": "planning_started", "operation_id": "plan-1"}, 2, 300, step=7)
    )
    mapper.finish()
    recording.flush(timeout_sec=2)
    recording.disconnect()
    saved = rows(path)
    actual = next(r for r in saved["/epochs/0/joints/actual"] if "Scalars:scalars" in r)
    assert actual["Scalars:scalars"] == [0.5]
    assert actual["sequence"] == 1 and actual["step"] == 7
    assert actual["source/sim/epoch/0"].value == 2_000_000_000
    target = next(r for r in saved["/epochs/0/joints/target"] if "Scalars:scalars" in r)
    assert target["Scalars:scalars"] == [0.6]
    assert "source/sim/epoch/0" not in target
    image = next(r for r in saved["/epochs/0/cameras/cam0"] if "Image:buffer" in r)
    assert image["source/sim/epoch/0"].value == 1_900_000_000
    assert image["sequence"] == 1
    event = next(r for r in saved["/events"] if r.get("sequence") == 2)
    assert event["sequence"] == 2 and "plan-1" in event["TextLog:text"][0]


def test_reset_and_unannounced_clock_regression_start_distinct_epochs(tmp_path):
    path = tmp_path / "epochs.rrd"
    recording = rr.RecordingStream("test")
    recording.save(path)
    mapper = RecordMapper(recording, live=False)
    for sequence, (event, seconds) in enumerate(
        [("step", 10.0), ("reset", 1.0), ("step", 2.0), ("step", 0.5)]
    ):
        mapper.log(
            Record(
                {
                    "event": event,
                    "observation": {
                        "state": {"joint_pos": [0.1]},
                        "state_time": seconds,
                        "extra": {"clock_id": "sim"},
                    },
                },
                sequence,
                100 + sequence,
            )
        )
    mapper.finish()
    recording.flush(timeout_sec=2)
    recording.disconnect()
    saved = rows(path)
    assert {
        r["sequence"] for r in saved["/epochs/1/joints/actual"] if "sequence" in r
    } == {1, 2}
    assert (
        next(r for r in saved["/epochs/2/joints/actual"] if "Scalars:scalars" in r)[
            "source/sim/epoch/2"
        ].value
        == 500_000_000
    )
    assert (
        next(r for r in saved["/epochs/0/joints/actual"] if "Scalars:scalars" in r)[
            "source/sim/epoch/0"
        ].value
        == 10_000_000_000
    )
    blueprint = RrdReader(path).blueprints()[0]
    queries = "\n".join(
        str(c.to_record_batch().to_pylist())
        for c in RrdReader(path).stream(store=blueprint)
    )
    assert "/epochs/0/joints/**" in queries
    assert "/epochs/1/joints/**" in queries
    assert "/epochs/2/joints/**" in queries
    assert "TextLog" not in queries


def test_generic_source_clock_regression_starts_a_new_epoch(tmp_path):
    path = tmp_path / "source-clock.rrd"
    recording = rr.RecordingStream("test")
    recording.save(path)
    mapper = RecordMapper(recording)
    mapper.log(
        Record({"value": 1}, 0, 100, timestamp_ns=10_000_000_000, clock_id="sim")
    )
    mapper.log(Record({"value": 2}, 1, 200, timestamp_ns=1_000_000_000, clock_id="sim"))
    mapper.finish()
    recording.flush(timeout_sec=2)
    recording.disconnect()
    saved = rows(path)
    assert any(
        "record_source/sim/epoch/1" in row for row in saved["/epochs/1/metrics/value"]
    )


@pytest.mark.parametrize("setup_event", ["experiment_setup", "robot.prepared"])
def test_robot_pose_uses_recorded_coordinate_mapping_without_clamping(
    tmp_path, setup_event
):
    path = tmp_path / "pose.rrd"
    recording = rr.RecordingStream("test")
    recording.save(path)
    mapper = RecordMapper(recording)
    mapper.log(
        Record(
            {
                "event": setup_event,
                "joint_names": ["encoder"],
                "model_digest": "known-model",
                "model": {
                    "urdf": '<robot name="test"><link name="base"/><link name="tip"/>'
                    '<joint name="hinge" type="continuous"><parent link="base"/><child link="tip"/>'
                    '<axis xyz="0 0 1"/></joint></robot>',
                    "coordinates": [
                        {
                            "joint": "encoder",
                            "model_joint": "hinge",
                            "scale": 2.0,
                            "offset": 0.1,
                        }
                    ],
                },
            },
            0,
            100,
        )
    )
    mapper.log(
        Record(
            {"event": "step", "observation": {"state": {"joint_pos": [0.2]}}}, 1, 200
        )
    )
    mapper.finish()
    recording.flush(timeout_sec=2)
    recording.disconnect()
    saved = rows(path)
    pose = next(
        r
        for entity, entries in saved.items()
        if entity.startswith("/epochs/0/robot/joints/moving/")
        for r in entries
        if r.get("sequence") == 1
    )
    assert pose["Transform3D:quaternion"][0][2] == pytest.approx(np.sin(0.25))
    assert pose["Transform3D:quaternion"][0][3] == pytest.approx(np.cos(0.25))
    assert pose["Transform3D:parent_frame"] == ["epoch/0/base"]
    assert any("known-model" in r["TextDocument:text"][0] for r in saved["/model"])


def test_joint_transforms_have_one_frame_pair_per_entity(tmp_path):
    path = tmp_path / "joints.rrd"
    recording = rr.RecordingStream("test")
    recording.save(path)
    mapper = RecordMapper(recording)
    mapper.log(
        Record(
            {
                "event": "experiment_setup",
                "joint_names": ["a", "b"],
                "model": {
                    "urdf": '<robot name="test"><link name="base"/><link name="a"/><link name="b"/>'
                    '<joint name="a" type="continuous"><parent link="base"/><child link="a"/></joint>'
                    '<joint name="b" type="continuous"><parent link="a"/><child link="b"/></joint></robot>',
                    "coordinates": [
                        {"joint": name, "model_joint": name} for name in ("a", "b")
                    ],
                },
            },
            0,
            100,
        )
    )
    mapper.log(Record({"event": "step", "state": {"joint_pos": [0.1, 0.2]}}, 1, 200))
    mapper.finish()
    recording.flush(timeout_sec=2)
    recording.disconnect()
    saved = rows(path)
    transforms = [
        (entity, row)
        for entity, entries in saved.items()
        for row in entries
        if row.get("sequence") == 1 and row.get("Transform3D:child_frame")
    ]
    assert len(transforms) == 2
    assert len({entity for entity, _ in transforms}) == 2
    assert {row["Transform3D:child_frame"][0] for _, row in transforms} == {
        "epoch/0/a",
        "epoch/0/b",
    }
    assert all(len(row["Transform3D:parent_frame"]) == 1 for _, row in transforms)


def test_preview_frames_are_independently_readable_and_depth_remains_lossless(tmp_path):
    path = tmp_path / "video.rrd"
    recording = rr.RecordingStream("test")
    recording.save(path)
    mapper = RecordMapper(recording, preview=True)
    depth = np.array([[0, 65535], [100, 257]], np.uint16)
    for i in range(3):
        mapper.log(
            Record(
                {
                    "event": "step",
                    "images": {"rgb": np.full((16, 16, 3), 50 + i * 50, np.uint8)},
                    "state": {"depth": depth},
                    "units": {"depth": "mm"},
                },
                i,
                100 + i,
            )
        )
    mapper.finish()
    recording.flush(timeout_sec=2)
    recording.disconnect()
    blueprint = RrdReader(path).blueprints()[0]
    queries = "\n".join(
        str(c.to_record_batch().to_pylist())
        for c in RrdReader(path).stream(store=blueprint)
    )
    assert "TextLog" in queries
    saved = rows(path)
    samples = sorted(
        (r for r in saved["/epochs/0/cameras/rgb"] if r.get("Image:buffer")),
        key=lambda r: r["sequence"],
    )
    assert len(samples) == 3
    for i, row in enumerate(samples):
        pixels = np.frombuffer(bytes(row["Image:buffer"][0]), dtype=np.uint8)
        np.testing.assert_array_equal(
            pixels, np.full(16 * 16 * 3, 50 + i * 50, np.uint8)
        )
    depth_row = next(
        r for r in saved["/epochs/0/state/depth"] if r.get("DepthImage:buffer")
    )
    np.testing.assert_array_equal(
        np.frombuffer(bytes(depth_row["DepthImage:buffer"][0]), dtype=np.uint16),
        depth.ravel(),
    )
    assert depth_row["DepthImage:meter"] == [1000.0]


def test_missing_mesh_is_visible_while_joint_pose_remains_available(tmp_path):
    path = tmp_path / "missing-mesh.rrd"
    recording = rr.RecordingStream("test")
    recording.save(path)
    mapper = RecordMapper(recording)
    mapper.log(
        Record(
            {
                "event": "experiment_setup",
                "joint_names": ["hinge"],
                "model": {
                    "urdf": '<robot name="test"><link name="base"><visual><geometry>'
                    '<mesh filename="missing.stl"/></geometry></visual></link><link name="tip"/>'
                    '<joint name="hinge" type="continuous"><parent link="base"/><child link="tip"/>'
                    '<axis xyz="0 0 1"/></joint></robot>',
                    "coordinates": [{"joint": "hinge", "model_joint": "hinge"}],
                },
            },
            0,
            100,
        )
    )
    mapper.log(
        Record(
            {"event": "step", "observation": {"state": {"joint_pos": [0.2]}}}, 1, 200
        )
    )
    mapper.finish()
    recording.flush(timeout_sec=2)
    recording.disconnect()
    saved = rows(path)
    assert any(
        "missing.stl" in r["TextDocument:text"][0] for r in saved["/model/status"]
    )
    assert any(
        r.get("sequence") == 1
        for entity, entries in saved.items()
        if entity.startswith("/epochs/0/robot/joints/moving/")
        for r in entries
    )

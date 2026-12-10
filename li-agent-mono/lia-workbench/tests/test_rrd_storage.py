import numpy as np
import rerun as rr
import time
from rerun.chunk import RrdReader

from lia_workbench import Recorder, read_metadata, read_records
import pytest


def camera_observation(sample_id="sample-a", *, value=7, name="cam0", stamp=1.0):
    return {
        "event": "step",
        "observation": {
            "images": {name: np.full((4, 6, 3), value, np.uint8)},
            "image_times": {name: stamp},
            "extra": {
                "clock_id": "sim",
                "sensors": {
                    name: {
                        "sample_id": sample_id,
                        "stamp_ns": round(stamp * 1e9),
                        "clock_id": "sim",
                    }
                },
            },
        },
    }


def image_rows(path):
    return sorted(
        [
            (str(chunk.entity_path), row)
            for chunk in RrdReader(path).stream()
            if "Image:buffer" in chunk.to_record_batch().schema.names
            for row in chunk.to_record_batch().to_pylist()
            if row.get("Image:buffer")
        ],
        key=lambda item: item[1]["sequence"],
    )


def test_repeated_camera_sample_is_stored_once_and_read_back_across_batches(tmp_path):
    from lia_workbench.record import Record
    from lia_workbench.record.rrd import Writer

    path = tmp_path / "repeated.rrd"
    writer = Writer(path, {})
    for i in range(10):
        writer.write(Record(camera_observation(), i, i + 100, step=i))
        writer.flush()
    writer.close({}, False)
    assert len(image_rows(path)) == 1
    assert read_metadata(path)["format_version"] == 1
    records = read_records(path)
    first = next(records)
    first.data["observation"]["images"]["cam0"][:] = 99
    for i, record in enumerate(records, 1):
        assert record.sequence == i and record.step == i
        np.testing.assert_array_equal(
            record.data["observation"]["images"]["cam0"],
            np.full((4, 6, 3), 7, np.uint8),
        )
        assert record.data["observation"]["image_times"]["cam0"] == 1.0
    assert i == 9


@pytest.mark.parametrize("change", ["shape", "dtype", "stamp", "encoding"])
def test_same_sample_identity_cannot_change_its_metadata(tmp_path, change):
    from lia_workbench import RecordingError

    first, second = camera_observation(), camera_observation()
    if change == "shape":
        second["observation"]["images"]["cam0"] = np.full((2, 3, 3), 7, np.uint8)
    elif change == "dtype":
        second["observation"]["images"]["cam0"] = first["observation"]["images"][
            "cam0"
        ].astype(np.uint16)
    elif change == "stamp":
        second["observation"]["extra"]["sensors"]["cam0"]["stamp_ns"] += 1
    else:
        second["observation"]["extra"]["sensors"]["cam0"]["encoding"] = "mono8"
    path = tmp_path / "invalid.rrd"
    with pytest.raises(RecordingError, match="sample identity"):
        with Recorder(path) as recorder:
            recorder.log(first)
            recorder.log(second)
    assert not path.exists()


def test_camera_reuse_keeps_observation_presence_and_independent_sampling(tmp_path):
    import copy

    samples = [
        camera_observation("a"),
        camera_observation("a"),
        camera_observation("b", value=8),
        camera_observation("a"),
        camera_observation(None),
        camera_observation(None),
        {"event": "step", "observation": {"images": {}}},
        camera_observation("a"),
        camera_observation("a"),
    ]
    samples[-2]["event"] = "reset"
    for sample in samples:
        observation = sample["observation"]
        observation["images"]["cam1"] = np.full((4, 6, 3), 9, np.uint8)
        observation.setdefault("extra", {}).setdefault("sensors", {})["cam1"] = {
            "sample_id": "independent",
            "stamp_ns": 1_000_000_000,
            "clock_id": "sim",
        }
    path = tmp_path / "sampling.rrd"
    expected = copy.deepcopy(samples)
    with Recorder(path) as recorder:
        for sample in samples:
            recorder.log(sample)
    rows = image_rows(path)
    assert [
        (entity, row["sequence"]) for entity, row in rows if entity.endswith("/cam0")
    ] == [
        ("/epochs/0/cameras/cam0", 0),
        ("/epochs/0/cameras/cam0", 2),
        ("/epochs/0/cameras/cam0", 3),
        ("/epochs/0/cameras/cam0", 4),
        ("/epochs/0/cameras/cam0", 5),
        ("/epochs/1/cameras/cam0", 7),
    ]
    assert [
        (entity, row["sequence"]) for entity, row in rows if entity.endswith("/cam1")
    ] == [("/epochs/0/cameras/cam1", 0), ("/epochs/1/cameras/cam1", 7)]
    for actual, wanted in zip(read_records(path), expected, strict=True):
        images = actual.data["observation"].pop("images")
        original = wanted["observation"].pop("images")
        assert images.keys() == original.keys()
        for name in images:
            np.testing.assert_array_equal(images[name], original[name])
        assert actual.data == wanted


def test_camera_clock_reset_writes_a_self_contained_epoch(tmp_path):
    path = tmp_path / "clock-reset.rrd"
    with Recorder(path) as recorder:
        for stamp in [2.0, 2.0, 1.0, 1.0]:
            recorder.log(camera_observation(stamp=stamp))
    assert [(entity, row["sequence"]) for entity, row in image_rows(path)] == [
        ("/epochs/0/cameras/cam0", 0),
        ("/epochs/1/cameras/cam0", 2),
    ]
    assert len(list(read_records(path))) == 4


def test_same_camera_can_move_between_flat_and_nested_records(tmp_path):
    path = tmp_path / "layout.rrd"
    sample = camera_observation()
    with Recorder(path) as recorder:
        recorder.log(sample["observation"])
        recorder.log(sample)
    saved = list(read_records(path))
    assert len(image_rows(path)) == 1
    np.testing.assert_array_equal(
        saved[0].data["images"]["cam0"], saved[1].data["observation"]["images"]["cam0"]
    )


def test_tactile_images_reuse_sample_payloads(tmp_path):
    sample = camera_observation()
    sample["observation"]["extra"]["sensors"]["cam0"]["kind"] = "tactile"
    path = tmp_path / "tactile.rrd"
    with Recorder(path) as recorder:
        recorder.log(sample)
        recorder.log(sample)
    assert len(image_rows(path)) == 1
    saved = list(read_records(path))
    assert len(saved) == 2
    np.testing.assert_array_equal(
        saved[1].data["observation"]["images"]["cam0"],
        sample["observation"]["images"]["cam0"],
    )


@pytest.mark.parametrize("preview,expected", [(False, 1), (True, 2)])
def test_preview_keeps_self_contained_images_for_repeated_samples(
    tmp_path, preview, expected
):
    from lia_workbench import Record
    from lia_workbench.integrations.rerun import RecordMapper

    path = tmp_path / "preview.rrd"
    recording = rr.RecordingStream("preview-test")
    recording.save(path)
    mapper = RecordMapper(recording, preview=preview)
    for sequence in [5, 9]:
        mapper.log(Record(camera_observation(), sequence, sequence))
    mapper.finish()
    recording.flush(timeout_sec=2)
    recording.disconnect()
    rows = image_rows(path)
    assert len(rows) == expected
    assert rows[0][1]["sequence"] == 5


@pytest.mark.parametrize("fault", ["missing", "future", "camera", "epoch", "version"])
@pytest.mark.parametrize("kind", ["image", "depth"])
def test_invalid_image_reference_or_version_is_rejected(tmp_path, fault, kind):
    from lia_workbench import RecordingError
    from lia_workbench.record.rrd import read_diagnostic_records
    from rerun.chunk import Chunk
    import pyarrow as pa

    source = tmp_path / "source.rrd"
    sample = camera_observation()
    if kind == "depth":
        observation = sample["observation"]
        del observation["images"]
        observation["state"] = {"cam0": np.full((4, 6, 1), 7, np.uint16)}
        observation["extra"]["sensors"]["cam0"]["kind"] = "depth"
    with Recorder(source) as recorder:
        recorder.log(sample)
        recorder.log(sample)
    path = tmp_path / "corrupt.rrd"
    output = rr.RecordingStream("invalid", send_properties=False)
    output.save(path)
    changed = False
    for chunk in RrdReader(source).stream():
        batch = chunk.to_record_batch()
        column = "lia.image_sequence"
        if (
            fault == "version"
            and str(chunk.entity_path) == "/lia/description"
            and "lia.fields.int" in batch.schema.names
        ):
            column = "lia.fields.int"
            rows = batch.column(column).to_pylist()
            for row in rows:
                for field in row or []:
                    if field["path"] == "format_version":
                        field["value"] = 999
                        changed = True
            batch = batch.set_column(
                batch.schema.get_field_index(column),
                batch.schema.field(column),
                pa.array(rows, type=batch.column(column).type),
            )
        elif column in batch.schema.names:
            rows = batch.column(column).to_pylist()
            for i, sequence in enumerate(batch.column("sequence").to_pylist()):
                if sequence == 1:
                    rows[i] = [
                        -1 if fault == "missing" else 2 if fault == "future" else 0
                    ]
                    changed = True
            batch = batch.set_column(
                batch.schema.get_field_index(column),
                batch.schema.field(column),
                pa.array(rows, type=batch.column(column).type),
            )
            if fault in ("camera", "epoch"):
                for i, sequence in enumerate(batch.column("sequence").to_pylist()):
                    one = batch.slice(i, 1)
                    entity = str(chunk.entity_path)
                    if sequence == 1:
                        group = "cameras" if kind == "image" else "state"
                        entity = (
                            f"/epochs/0/{group}/other"
                            if fault == "camera"
                            else f"/epochs/1/{group}/cam0"
                        )
                    one = one.replace_schema_metadata(
                        {**one.schema.metadata, b"rerun:entity_path": entity.encode()}
                    )
                    output.send_chunks(Chunk.from_record_batch(one, entity_path=entity))
                continue
        output.send_chunks(Chunk.from_record_batch(batch))
    output.flush(timeout_sec=2)
    output.disconnect()
    assert changed
    with pytest.raises(RecordingError, match="image|version"):
        list(read_records(path))
    status = {}
    prefix = list(read_diagnostic_records(path, status))
    assert status["state"] == "partial" and status["error"]
    assert len(prefix) == (0 if fault == "version" else 1)


def test_camera_pixels_keep_original_values_and_byte_order(tmp_path):
    path = tmp_path / "endian.rrd"
    frame = np.array([[1, 256]], dtype=">u2")
    with Recorder(path) as recorder:
        recorder.log({"event": "step", "images": {"cam": frame}})
    saved = next(read_records(path)).data["images"]["cam"]
    assert saved.dtype == frame.dtype
    np.testing.assert_array_equal(saved, frame)


@pytest.mark.parametrize(
    "data",
    [
        {"observation": 5},
        {"state": "ready"},
        {"images": "pending"},
        {"action": "open"},
        {"observation": {"state_time": "unknown"}},
        {"images": {"status": "missing"}},
        {"state": {"nested": [[1], [1, 2]]}},
        {"state": {"depth": [[[1, 2, 3]]]}},
        {"event": "experiment_setup", "joint_names": 5, "model": {"urdf": 3}},
    ],
)
def test_generic_fields_are_not_required_to_follow_robot_schemas(tmp_path, data):
    path = tmp_path / "generic.rrd"
    with Recorder(path) as recorder:
        recorder.log(data)
    assert next(read_records(path)).data == data


def test_saved_record_is_directly_viewable_and_queryable_by_rerun(tmp_path):
    path = tmp_path / "records.rrd"
    frame = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    with Recorder(path) as recorder:
        recorder.log(
            {
                "event": "step",
                "action": np.array([0.25]),
                "operation_id": "move-1",
                "observation": {
                    "images": {"cam0": frame},
                    "state": {"joint_pos": np.array([0.2])},
                },
            },
            step=7,
        )
    batches = [
        (str(chunk.entity_path), chunk.to_record_batch())
        for chunk in RrdReader(path).store().stream()
    ]
    assert any("Image:buffer" in batch.schema.names for _, batch in batches)
    assert any("Scalars:scalars" in batch.schema.names for _, batch in batches)
    assert all("payload" not in batch.schema.names for _, batch in batches)
    fields = next(batch for entity, batch in batches if entity == "/lia/records")
    assert {"path": "data/operation_id", "value": "move-1"} in fields.column(
        "lia.fields.str"
    )[0].as_py()
    saved = list(read_records(path))
    np.testing.assert_array_equal(saved[0].data["observation"]["images"]["cam0"], frame)


def test_configuration_keys_do_not_expand_the_native_component_schema(tmp_path):
    path = tmp_path / "config.rrd"
    config = {f"joint_{i}": {"name": str(i), "limit": i / 1000} for i in range(1000)}
    with Recorder(path) as recorder:
        recorder.log({"config": config})
        recorder.log({"event": "step", "value": 1})
    components = {
        name
        for chunk in RrdReader(path).store().stream()
        for name in chunk.to_record_batch().schema.names
        if name.startswith("lia.")
    }
    assert len(components) < 20
    assert next(read_records(path)).data["config"] == config


def test_new_records_are_rrd_with_exact_payload_and_completed_manifest(tmp_path):
    path = tmp_path / "records.rrd"
    source = np.array([0, 65535], dtype=">u2")
    with Recorder(
        path, metadata={"run": {"id": "run-rrd"}, "tuple": (True, None)}
    ) as recorder:
        recorder.log(
            {"depth": source, "blob": b"\x00\xff"},
            step=9,
            timestamp_ns=-1,
            clock_id="sim",
        )
        source[:] = 0
        recorder.log({"metric": np.array([np.nan, np.inf, 0.125], np.float32)}, step=2)
    assert RrdReader(path).recordings()[0].recording_id == "run-rrd"
    records = list(read_records(path))
    assert [r.sequence for r in records] == [0, 1]
    assert [r.step for r in records] == [9, 2]
    assert records[0].data["depth"].dtype.str == ">u2"
    assert records[0].data["depth"].tolist() == [0, 65535]
    assert records[0].data["blob"] == b"\x00\xff"
    assert records[0].timestamp_ns == -1 and records[0].clock_id == "sim"
    np.testing.assert_array_equal(records[1].data["metric"], [np.nan, np.inf, 0.125])
    assert read_metadata(path)["metadata"]["tuple"] == (True, None)
    assert not recorder.partial_path.exists()


def test_field_changes_and_arrays_remain_native_and_lossless(tmp_path):
    path = tmp_path / "changing.rrd"
    samples = [
        {
            "event": "setup",
            "model": {"name": "arm"},
            "empty": {},
            "tuple": (1, "two", None),
        },
        {
            "event": "step",
            "action": np.array([0.25]),
            "extra": {"new_field": 2**64 - 1},
        },
        {
            "event": "step",
            "action": np.array([], np.float32),
            "bools": np.array([True, False]),
        },
        {"event": "stop", "confirmed": True, "scalar": np.array(3, dtype=np.int16)},
    ]
    with Recorder(path) as recorder:
        for sample in samples:
            recorder.log(sample)
    saved = list(read_records(path))
    assert saved[0].data == samples[0]
    assert saved[1].data["extra"] == samples[1]["extra"]
    assert saved[2].data["action"].shape == (0,)
    np.testing.assert_array_equal(saved[2].data["bools"], samples[2]["bools"])
    assert saved[3].data["confirmed"] is True
    assert saved[3].data["scalar"].shape == ()


def test_native_records_use_framework_batches_instead_of_one_chunk_per_field_per_step(
    tmp_path,
):
    path = tmp_path / "batched.rrd"
    with Recorder(path, close_timeout_s=10) as recorder:
        for i in range(100):
            recorder.log(
                {
                    "event": "step",
                    "action": np.arange(14) + i,
                    "observation": {
                        "state": {"joint_pos": np.arange(14) + i + 0.1},
                        "images": {"cam0": np.full((16, 16, 3), i, np.uint8)},
                    },
                }
            )
    store = RrdReader(path).store()
    assert len(store) < 300
    saved = list(read_records(path))
    assert len(saved) == 100
    for i, record in enumerate(saved):
        assert record.sequence == i
        assert record.data["observation"]["images"]["cam0"][0, 0, 0] == i


def test_recorded_field_names_follow_rerun_entity_path_escaping(tmp_path):
    path = tmp_path / "names.rrd"
    samples = {
        name: np.eye(4) for name in ["base<-table", "a/b", "a%3C", "相机 光", "a\\b"]
    }
    with Recorder(path) as recorder:
        recorder.log({"transforms": samples})
    saved = next(read_records(path)).data["transforms"]
    assert saved.keys() == samples.keys()
    for name, value in samples.items():
        np.testing.assert_array_equal(saved[name], value)


def test_sdk_batches_own_frames_after_shared_slots_are_reused(tmp_path):
    path = tmp_path / "ownership.rrd"
    frame = np.zeros((16, 16, 3), np.uint8)
    with Recorder(path, max_pending_bytes=64 * 1024) as recorder:
        for i in range(100):
            frame.fill(i)
            recorder.log({"event": "step", "observation": {"images": {"cam0": frame}}})
            time.sleep(0.005)
    for i, record in enumerate(read_records(path)):
        assert np.all(record.data["observation"]["images"]["cam0"] == i)

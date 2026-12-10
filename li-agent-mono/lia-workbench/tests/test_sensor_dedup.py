import numpy as np
import pytest
from rerun.chunk import RrdReader

from lia_workbench import Record, Recorder, read_records
from lia_workbench.record.rrd import Writer


def depth_observation(
    name="depth", sample_id="d", *, stamp=1_000_000_000, dtype="uint16"
):
    array = np.array([0, 1, 256, 65535, 1000, 2000], dtype=dtype).reshape(2, 3, 1)
    if array.dtype.kind == "f":
        array.ravel()[2:] = [0.125, np.nan, np.inf, -np.inf]
    return {
        "event": "step",
        "observation": {
            "state": {name: array},
            "extra": {
                "sensors": {
                    name: {
                        "kind": "depth",
                        "sample_id": sample_id,
                        "stamp_ns": stamp,
                        "clock_id": "sim",
                        "unit": "mm" if array.dtype.kind == "u" else "m",
                    }
                }
            },
        },
    }


def payload_rows(path, component):
    return sorted(
        [
            (str(chunk.entity_path), row)
            for chunk in RrdReader(path).stream()
            if component in chunk.to_record_batch().schema.names
            for row in chunk.to_record_batch().to_pylist()
            if row.get(component)
        ],
        key=lambda item: item[1]["sequence"],
    )


@pytest.mark.parametrize("name,dtype", [("depth", ">u2"), ("finger/depth", "<f4")])
def test_depth_reuses_native_payload_across_flushes_without_tensor_copy(
    tmp_path, name, dtype
):
    sample = depth_observation(name, dtype=dtype)
    expected = sample["observation"]["state"][name].copy()
    path = tmp_path / "depth.rrd"
    writer = Writer(path, {})
    for i in range(10):
        writer.write(Record(sample, i, i + 100))
        writer.flush()
    writer.close({}, False)
    rows = payload_rows(path, "DepthImage:buffer")
    assert len(rows) == 1
    assert not payload_rows(path, "Tensor:data")
    assert rows[0][1]["DepthImage:meter"] == [
        1000.0 if expected.dtype.kind == "u" else 1.0
    ]
    assert rows[0][1]["source/sim/epoch/0"].value == 1_000_000_000
    for i, record in enumerate(read_records(path)):
        actual = record.data["observation"]["state"][name]
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
        assert record.data["observation"]["extra"] == sample["observation"]["extra"]
        actual[:] = 42
    assert i == 9


def test_depth_presence_identity_and_epoch_keep_exact_observations(tmp_path):
    import copy

    samples = [depth_observation(sample_id=s) for s in ("a", "a", "b", "a", None, None)]
    samples.append({"event": "step", "observation": {"state": {}}})
    samples.extend([depth_observation(), depth_observation()])
    samples[7]["event"] = "reset"
    samples.extend([depth_observation(stamp=0), depth_observation(stamp=0)])
    for sample in samples:
        obs = sample["observation"]
        obs["images"] = {"touch": np.arange(6, dtype=np.uint8).reshape(2, 3, 1)}
        obs.setdefault("extra", {}).setdefault("sensors", {})["touch"] = {
            "kind": "tactile",
            "sample_id": "t",
            "stamp_ns": 1_000_000_000,
            "clock_id": "sim",
        }
    expected = copy.deepcopy(samples)
    path = tmp_path / "epochs.rrd"
    with Recorder(path) as recorder:
        for sample in samples:
            recorder.log(sample)
    assert [(e, r["sequence"]) for e, r in payload_rows(path, "DepthImage:buffer")] == [
        ("/epochs/0/state/depth", i) for i in (0, 2, 3, 4, 5)
    ] + [("/epochs/1/state/depth", 7), ("/epochs/2/state/depth", 9)]
    assert [(e, r["sequence"]) for e, r in payload_rows(path, "Image:buffer")] == [
        ("/epochs/0/cameras/touch", 0),
        ("/epochs/1/cameras/touch", 7),
        ("/epochs/2/cameras/touch", 9),
    ]
    for record, wanted in zip(read_records(path), expected, strict=True):
        actual = record.data["observation"]
        original = wanted["observation"]
        for section in ("images", "state"):
            fields, originals = actual.pop(section), original.pop(section)
            assert fields.keys() == originals.keys()
            for name in fields:
                np.testing.assert_array_equal(fields[name], originals[name])
        assert record.data == wanted


@pytest.mark.parametrize("change", ["unit", "shape", "dtype", "stamp"])
def test_depth_identity_conflicts_fail_the_recording(tmp_path, change):
    from lia_workbench import RecordingError

    first, second = depth_observation(), depth_observation()
    obs = second["observation"]
    if change == "unit":
        obs["extra"]["sensors"]["depth"]["unit"] = "m"
    elif change == "shape":
        obs["state"]["depth"] = obs["state"]["depth"][..., 0]
    elif change == "dtype":
        obs["state"]["depth"] = obs["state"]["depth"].astype(np.float32)
    else:
        obs["extra"]["sensors"]["depth"]["stamp_ns"] += 1
    path = tmp_path / "conflict.rrd"
    with pytest.raises(RecordingError, match="sample identity"):
        with Recorder(path) as recorder:
            recorder.log(first)
            recorder.log(second)
    assert not path.exists()


def test_depth_without_identity_has_one_native_payload_per_observation(tmp_path):
    sample = depth_observation()
    sample["observation"].pop("extra")
    sample["observation"]["units"] = {"depth": "mm"}
    path = tmp_path / "no-identity.rrd"
    with Recorder(path) as recorder:
        recorder.log(sample)
        recorder.log(sample)
    rows = payload_rows(path, "DepthImage:buffer")
    assert len(rows) == 2 and all(r["DepthImage:meter"] == [1000.0] for _, r in rows)
    assert not payload_rows(path, "Tensor:data")
    assert len(list(read_records(path))) == 2


def test_same_named_image_and_depth_fields_do_not_share_payloads(tmp_path):
    sample = depth_observation("finger")
    sample["observation"]["images"] = {"finger": np.full((2, 3, 1), 9, np.uint16)}
    path = tmp_path / "names.rrd"
    with Recorder(path) as recorder:
        recorder.log(sample["observation"])
        recorder.log(sample)
    assert len(payload_rows(path, "DepthImage:buffer")) == 2
    saved = list(read_records(path))
    for obs in (saved[0].data, saved[1].data["observation"]):
        np.testing.assert_array_equal(
            obs["images"]["finger"], sample["observation"]["images"]["finger"]
        )
        np.testing.assert_array_equal(
            obs["state"]["finger"], sample["observation"]["state"]["finger"]
        )


def test_preview_depth_and_tactile_keep_independent_pixels_and_source_times(tmp_path):
    import rerun as rr
    from lia_workbench.integrations.rerun import RecordMapper

    sample = depth_observation("finger/depth", dtype=np.float32)
    sample["observation"]["images"] = {"touch": np.ones((2, 3, 1), np.uint8)}
    sample["observation"]["extra"]["sensors"]["touch"] = {
        "kind": "tactile",
        "sample_id": "t",
        "stamp_ns": 2_000_000_000,
        "clock_id": "sim",
    }
    sample["observation"]["state_time"] = 3.0
    sample["observation"]["extra"]["clock_id"] = "sim"
    path = tmp_path / "preview.rrd"
    recording = rr.RecordingStream("sensor-preview")
    recording.save(path)
    mapper = RecordMapper(recording, preview=True)
    for sequence in (5, 9):
        mapper.log(Record(sample, sequence, sequence))
    mapper.finish()
    recording.flush(timeout_sec=2)
    recording.disconnect()
    for component, stamp in [
        ("DepthImage:buffer", 1_000_000_000),
        ("Image:buffer", 2_000_000_000),
    ]:
        rows = payload_rows(path, component)
        assert [r["sequence"] for _, r in rows] == [5, 9]
        assert all(r["source/sim/epoch/0"].value == stamp for _, r in rows)
    assert payload_rows(path, "DepthImage:buffer")[0][1]["DepthImage:meter"] == [1.0]
    origins = [
        origin
        for blueprint in RrdReader(path).blueprints()
        for c in RrdReader(path).stream(store=blueprint)
        if "ViewBlueprint:space_origin" in c.to_record_batch().schema.names
        for row in c.to_record_batch().column("ViewBlueprint:space_origin").to_pylist()
        for origin in row or []
    ]
    assert payload_rows(path, "DepthImage:buffer")[0][0] in origins

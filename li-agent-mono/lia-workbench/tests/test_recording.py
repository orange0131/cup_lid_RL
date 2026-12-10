import importlib.util
import os
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest
from rerun.chunk import RrdReader

from lia_workbench import Record, Recorder, RecordingError, read_metadata, read_records


def data():
    return {
        "score": 0.95,
        "success": True,
        "text": "触觉测评",
        "optional": None,
        "blob": b"\x00\xff",
        "raw": np.arange(6, dtype=np.uint8).reshape(2, 3, 1)[:, ::-1],
        "depth": np.array([0, 256, 65535, 1, 2, 3], dtype=">u2").reshape(2, 3, 1),
        "metric_depth": np.array([np.nan, np.inf, 0, 0.125, 1, 2], np.float32).reshape(
            2, 3, 1
        ),
        "nested": {"tuple": (True, None), "scalar": np.float32(0.5)},
    }


def assert_data(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(actual[key], value)
            assert actual[key].dtype == value.dtype
        else:
            assert actual[key] == value


def test_roundtrip_snapshots_arrays_metadata_and_independent_clocks(tmp_path):
    path = tmp_path / "trial.rrd"
    metadata = {"task": "grasp", "seed": 42}
    recorder = Recorder(path, metadata=metadata)
    source = data()
    sample_metadata = {"depth": {"unit": "mm", "frame_id": "camera"}}
    recorder.log(
        source,
        step=42,
        timestamp_ns=2_000_000_123,
        clock_id="sensor",
        metadata=sample_metadata,
    )
    source["raw"][:] = 99
    source["depth"][:] = 0
    metadata["task"] = "mutated"
    sample_metadata["depth"]["frame_id"] = "mutated"
    recorder.log(data(), step=3, timestamp_ns=-1, clock_id="simulation")
    recorder.log({"metric": 1})
    assert not path.exists()
    recorder.close(metadata={"reason": "finished"})
    recorder.close()
    saved = list(read_records(path))
    assert len(saved) == 3 and all(isinstance(record, Record) for record in saved)
    assert [record.sequence for record in saved] == [0, 1, 2]
    assert [record.step for record in saved] == [42, 3, None]
    assert [record.timestamp_ns for record in saved] == [2_000_000_123, -1, None]
    assert [record.clock_id for record in saved] == ["sensor", "simulation", None]
    assert saved[0].metadata == {"depth": {"unit": "mm", "frame_id": "camera"}}
    for record in saved[:2]:
        assert_data(record.data, data())
    assert read_metadata(path) == {
        "format_version": 1,
        "metadata": {"task": "grasp", "seed": 42},
        "completion": {"reason": "finished"},
    }
    chunks = RrdReader(path).store().stream().filter(content="/lia/records")
    assert sum(chunk.num_rows for chunk in chunks) == 3
    with pytest.raises(RecordingError, match="closed"):
        recorder.log(data())
    assert not recorder.partial_path.exists()


def test_submissions_keep_sequence_order(tmp_path):
    with Recorder(tmp_path / "sequence.rrd") as recorder:
        for i in range(100):
            recorder.log({"value": i})
    records = list(read_records(recorder.path))
    assert [r.sequence for r in records] == list(range(100))
    assert [r.data["value"] for r in records] == list(range(100))


def test_empty_recording_is_valid(tmp_path):
    with Recorder(tmp_path / "empty.rrd"):
        pass
    assert list(read_records(tmp_path / "empty.rrd")) == []
    assert read_metadata(tmp_path / "empty.rrd")["completion"] == {}


def test_first_record_does_not_load_the_whole_image_recording(tmp_path):
    path = tmp_path / "images.rrd"
    with Recorder(path) as recorder:
        for _ in range(32):
            recorder.log({"image": np.zeros((1024, 1024), np.uint8)})
    records = read_records(path)
    tracemalloc.start()
    try:
        first = next(records)
        assert first.sequence == 0
        assert first.data["image"].shape == (1024, 1024)
        assert tracemalloc.get_traced_memory()[1] < 12 * 1024**2
    finally:
        records.close()
        tracemalloc.stop()


def test_overflow_is_visible_and_only_leaves_incomplete_file(tmp_path):
    recorder = Recorder(tmp_path / "full.rrd", max_pending_bytes=1)
    with pytest.raises(RecordingError, match="pending"):
        recorder.log(data())
    with pytest.raises(RecordingError, match="pending"):
        recorder.close()
    assert not recorder.path.exists() and recorder.partial_path.exists()
    with pytest.raises(RecordingError, match="finalized"):
        list(read_records(recorder.partial_path))


@pytest.mark.parametrize("operation", ["write", "sync"])
def test_io_failure_is_reported_on_close(tmp_path, monkeypatch, operation):
    import lia_workbench.record.recorder as backend

    script = tmp_path / "faulty_writer.py"
    script.write_text(
        """
import os
from lia_workbench.record import _worker
original = _worker.Writer.write
def fail_write(*args, **kwargs):
    raise OSError('disk failure')
def fail_sync(*args, **kwargs):
    raise OSError('disk failure')
"""
        + (
            "_worker.Writer.write = fail_write\n"
            if operation == "write"
            else "os.fsync = fail_sync\n"
        )
        + "_worker.main()\n"
    )
    monkeypatch.setattr(
        backend,
        "_worker_command",
        lambda *args: [sys.executable, str(script), *map(str, args)],
    )
    recorder = Recorder(tmp_path / "failed.rrd")
    recorder.log(data())
    with pytest.raises(RecordingError, match="disk failure"):
        recorder.close()
    assert not recorder.path.exists() and recorder.partial_path.exists()
    with pytest.raises(RecordingError, match="finalized"):
        list(read_records(recorder.partial_path))


@pytest.mark.parametrize("suffix", ["", ".partial"])
def test_existing_files_are_never_overwritten(tmp_path, suffix):
    path = tmp_path / "existing.rrd"
    existing = tmp_path / ("existing.rrd" + suffix)
    existing.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        Recorder(path)
    assert existing.read_bytes() == b"keep"


def test_destination_created_during_recording_is_not_overwritten(tmp_path):
    recorder = Recorder(tmp_path / "race.rrd")
    recorder.log(data())
    recorder.path.write_bytes(b"keep")
    with pytest.raises(RecordingError):
        recorder.close()
    assert recorder.path.read_bytes() == b"keep" and recorder.partial_path.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"step": -1},
        {"step": True},
        {"step": 1.5},
        {"step": 2**64},
        {"step": 2**63},
        {"timestamp_ns": 1},
        {"clock_id": "sensor"},
        {"timestamp_ns": 1.0, "clock_id": "sensor"},
        {"timestamp_ns": 1, "clock_id": " "},
        {"timestamp_ns": -(2**63) - 1, "clock_id": "x"},
        {"timestamp_ns": 2**63, "clock_id": "x"},
        {"metadata": []},
    ],
)
def test_invalid_record_headers_fail_visibly(tmp_path, kwargs):
    recorder = Recorder(tmp_path / "invalid.rrd")
    with pytest.raises(RecordingError):
        recorder.log(data(), **kwargs)
    with pytest.raises(RecordingError):
        recorder.close()
    assert not recorder.path.exists()


@pytest.mark.parametrize(
    "value", [object(), {1: "value"}, np.array([object()], dtype=object)]
)
def test_unsupported_nested_data_is_never_silently_lost(tmp_path, value):
    recorder = Recorder(tmp_path / "invalid.rrd")
    with pytest.raises(RecordingError):
        recorder.log({"nested": value})
    with pytest.raises(RecordingError):
        recorder.close()
    assert not recorder.path.exists()


def test_partial_suffix_is_reserved(tmp_path):
    with pytest.raises(ValueError, match="reserved"):
        Recorder(tmp_path / "invalid.partial")


def test_reader_rejects_missing_records_even_with_a_complete_footer(tmp_path):
    from lia_workbench.record.rrd import Writer

    path = tmp_path / "missing.rrd"
    writer = Writer(path, {})
    writer.count = 1
    writer.close({}, False)
    with pytest.raises(RecordingError, match="expected 1 records"):
        list(read_records(path))


def test_reader_rejects_non_rrd_files(tmp_path):
    path = tmp_path / "invalid.rrd"
    path.write_bytes(b"not an RRD recording")
    with pytest.raises(RecordingError, match="Not an RRD"):
        list(read_records(path))


def test_external_import_and_recording_need_no_robot_framework(tmp_path):
    code = """
import sys
class BlockRobotImports:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'lia_robots', 'inspect_robots', 'rclpy'}:
            raise AssertionError('unexpected framework dependency: ' + fullname)
sys.meta_path.insert(0, BlockRobotImports())
import lia_workbench as wb
r = wb.Recorder('external.rrd')
r.log({'score': 1})
r.close()
assert list(wb.read_records(r.path))[0].data == {'score': 1}
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
    if os.environ.get("PIXI_ENVIRONMENT_NAME") == "recording":
        for name in ("lia_robots", "inspect_robots", "rclpy"):
            assert importlib.util.find_spec(name) is None

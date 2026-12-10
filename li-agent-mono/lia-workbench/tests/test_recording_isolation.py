import os
import signal
import time

import numpy as np
import pytest

from lia_workbench import Recorder, RecordingError, read_records


def test_stalled_consumer_never_blocks_submission_or_close(tmp_path):
    recorder = Recorder(
        tmp_path / "stalled.rrd", max_pending_bytes=2 * 1024**2, close_timeout_s=0.2
    )
    os.kill(recorder._process.pid, signal.SIGSTOP)
    try:
        started = time.monotonic()
        recorder.log({"image": np.zeros((1024, 1024), np.uint8)})
        with pytest.raises(RecordingError, match="pending"):
            recorder.log({"image": np.zeros((1024, 1024), np.uint8)})
        assert time.monotonic() - started < 0.2
        started = time.monotonic()
        with pytest.raises(RecordingError):
            recorder.close()
        assert time.monotonic() - started < 1.0
        assert recorder._process.poll() is not None
        assert recorder.partial_path.exists() and not recorder.path.exists()
    finally:
        if recorder._process.poll() is None:
            recorder._process.kill()
            recorder._process.wait(timeout=2)


def test_dead_consumer_is_reported_without_waiting(tmp_path):
    recorder = Recorder(tmp_path / "dead.rrd")
    recorder._process.kill()
    recorder._process.wait(timeout=2)
    started = time.monotonic()
    with pytest.raises(RecordingError, match="exited|closed"):
        recorder.log({"value": 1})
    assert time.monotonic() - started < 0.1
    with pytest.raises(RecordingError):
        recorder.close()
    assert not recorder.path.exists()


def test_slow_process_reaping_preserves_the_recording_failure(tmp_path, monkeypatch):
    import subprocess

    recorder = Recorder(tmp_path / "reaping.rrd", close_timeout_s=0.05)
    os.kill(recorder._process.pid, signal.SIGSTOP)
    wait = recorder._process.wait
    recorder._error = "original write failure"

    def delayed_wait(timeout):
        raise subprocess.TimeoutExpired("recording worker", timeout)

    monkeypatch.setattr(recorder._process, "wait", delayed_wait)
    try:
        with pytest.raises(RecordingError, match="original write failure"):
            recorder.close()
    finally:
        monkeypatch.setattr(recorder._process, "wait", wait)
        wait(timeout=2)
        with pytest.raises(RecordingError):
            recorder.close()


def test_control_process_does_not_encode_record_payloads(tmp_path, monkeypatch):
    import rerun as rr

    def forbid(*args, **kwargs):
        raise AssertionError("payload encoding ran in the control process")

    monkeypatch.setattr(rr, "RecordingStream", forbid)
    path = tmp_path / "isolated.rrd"
    with Recorder(path) as recorder:
        recorder.log({"image": np.arange(24, dtype=np.uint16).reshape(4, 6)[:, ::-1]})
    np.testing.assert_array_equal(
        next(read_records(path)).data["image"], np.arange(24).reshape(4, 6)[:, ::-1]
    )


def test_oversized_image_rejected_before_copy(tmp_path):
    recorder = Recorder(tmp_path / "large.rrd", max_record_bytes=1024)
    image = np.broadcast_to(np.uint8(0), (1024, 1024, 3))
    with pytest.raises(RecordingError, match="record|snapshot"):
        recorder.log({"image": image})
    with pytest.raises(RecordingError):
        recorder.close()


def test_concurrent_submission_is_rejected_without_waiting(tmp_path):
    recorder = Recorder(tmp_path / "concurrent.rrd")
    recorder._lock.acquire()
    try:
        started = time.monotonic()
        with pytest.raises(RecordingError, match="concurrent"):
            recorder.log({"value": 1})
        assert time.monotonic() - started < 0.1
    finally:
        recorder._lock.release()
        with pytest.raises(RecordingError):
            recorder.close()


def test_ring_wrap_reuses_only_acknowledged_snapshots(tmp_path):
    recorder = Recorder(tmp_path / "wrap.rrd", max_pending_bytes=2048)
    expected = []
    try:
        for i in range(20):
            value = np.full(700 + i % 3 * 40, i, dtype=np.uint8)
            recorder.log({"value": value})
            expected.append(value.copy())
            value.fill(99)
            deadline = time.monotonic() + 2
            while recorder._pending_count and time.monotonic() < deadline:
                recorder._drain()
                time.sleep(0.001)
            assert recorder._pending_count == 0
    finally:
        recorder.close()
    for record, value in zip(read_records(recorder.path), expected, strict=True):
        np.testing.assert_array_equal(record.data["value"], value)


def test_small_records_are_bounded_by_count(tmp_path):
    recorder = Recorder(
        tmp_path / "count.rrd", max_pending_records=2, close_timeout_s=0.1
    )
    os.kill(recorder._process.pid, signal.SIGSTOP)
    try:
        recorder.log({"i": 0})
        recorder.log({"i": 1})
        with pytest.raises(RecordingError, match="pending"):
            recorder.log({"i": 2})
    finally:
        with pytest.raises(RecordingError):
            recorder.close()


def test_preview_runs_outside_control_process(tmp_path, monkeypatch):
    import json
    import lia_workbench as wb
    from lia_workbench import visualization

    def forbid(*args, **kwargs):
        raise AssertionError("preview created in control process")

    monkeypatch.setattr(visualization.Preview, "__init__", forbid)
    run = wb.init(dir=tmp_path, review=False)
    try:
        run.log(
            {
                "event": "step",
                "images": {"camera": np.full((16, 16, 3), 42, dtype=np.uint8)},
            }
        )
    finally:
        run.finish()
    preview = json.loads((run.dir / "visualization.json").read_text())
    assert preview["state"] == "closed" and preview["processed"] == 1
    assert preview["process"]["pid"] != os.getpid()


def test_recording_process_exits_when_owner_disappears(tmp_path):
    import json
    import subprocess
    import sys
    from lia_workbench._live import is_alive

    code = """
import json
import os
from lia_workbench import Recorder
from lia_workbench._live import process_identity
recorder = Recorder('orphan.rrd')
print(json.dumps(process_identity(recorder._process.pid)), flush=True)
os._exit(0)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    identity = json.loads(result.stdout)
    deadline = time.monotonic() + 2
    while is_alive(identity) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not is_alive(identity)
    assert (tmp_path / "orphan.rrd.partial").exists()
    assert not (tmp_path / "orphan.rrd").exists()


def test_shared_memory_allocation_failure_is_visible_before_start(
    tmp_path, monkeypatch
):
    import errno
    import lia_workbench.record.recorder as backend

    def no_space(*args):
        raise OSError(errno.ENOSPC, "shared memory full")

    monkeypatch.setattr(backend.os, "posix_fallocate", no_space)
    with pytest.raises(OSError, match="shared memory full"):
        Recorder(tmp_path / "no-space.rrd")
    assert list(tmp_path.iterdir()) == []


def test_inspect_observation_keeps_snapshot_and_source_times(tmp_path):
    pytest.importorskip("inspect_robots")
    from inspect_robots.types import Observation
    from lia_workbench.integrations.inspect import (
        observation_data,
        observation_from_data,
    )

    source = Observation(
        images={"cam0": np.arange(12, dtype=np.uint8).reshape(2, 2, 3)},
        state={"joint_pos": np.array([0.1, 0.2])},
        image_times={"cam0": 1.25},
        state_time=1.5,
        extra={"clock_id": "simulation"},
    )
    with Recorder(tmp_path / "inspect.rrd") as recorder:
        recorder.log(observation_data(source))
        source.images["cam0"].fill(0)
        source.extra["clock_id"] = "changed"
    saved = observation_from_data(next(read_records(recorder.path)).data)
    np.testing.assert_array_equal(saved.images["cam0"], np.arange(12).reshape(2, 2, 3))
    assert saved.image_times == {"cam0": 1.25} and saved.state_time == 1.5
    assert saved.extra == {"clock_id": "simulation"}


def test_stalled_publication_is_covered_by_close_deadline(tmp_path, monkeypatch):
    import sys
    import lia_workbench.record.recorder as backend

    script = tmp_path / "stalled_publication.py"
    script.write_text("""
import os
import signal
from lia_workbench.record import _worker
def stall(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGSTOP)
os.link = stall
_worker.main()
""")
    original = os.link

    def delayed(*args, **kwargs):
        time.sleep(0.4)
        return original(*args, **kwargs)

    monkeypatch.setattr(backend.os, "link", delayed)
    monkeypatch.setattr(
        backend,
        "_worker_command",
        lambda *args: [sys.executable, str(script), *map(str, args)],
    )
    recorder = Recorder(tmp_path / "publication.rrd", close_timeout_s=0.15)
    recorder.log({"i": 1})
    started = time.monotonic()
    try:
        with pytest.raises(RecordingError, match="timed out"):
            recorder.close()
        assert time.monotonic() - started < 0.4
        assert not recorder.path.exists() and recorder.partial_path.exists()
    finally:
        if recorder._process.poll() is None:
            recorder._process.kill()
            recorder._process.wait(timeout=2)

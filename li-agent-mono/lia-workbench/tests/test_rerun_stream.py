import json
import os
import signal
import sys
import time

import numpy as np
import pytest

import lia_workbench as wb


def test_preview_allocation_failure_does_not_fail_recording(tmp_path, monkeypatch):
    import lia_workbench.record.recorder as backend

    script = tmp_path / "allocation_failure.py"
    script.write_text("""
from lia_workbench import visualization
from lia_workbench.record import _worker
def fail(*args, **kwargs):
    raise OSError('preview allocation unavailable')
visualization.tempfile.TemporaryFile = fail
_worker.main()
""")
    monkeypatch.setattr(
        backend,
        "_worker_command",
        lambda *args: [sys.executable, str(script), *map(str, args)],
    )
    with wb.Recorder(tmp_path / "records.rrd", preview_dir=tmp_path) as recorder:
        recorder.log({"value": 42})
    assert list(wb.read_records(recorder.path))[0].data["value"] == 42
    assert (
        json.loads((tmp_path / "visualization.json").read_text())["state"] == "failed"
    )


def test_preview_status_write_failure_cannot_fail_persistent_recording(
    tmp_path, monkeypatch
):
    import lia_workbench.record.recorder as backend

    script = tmp_path / "status_failure.py"
    script.write_text("""
from lia_workbench import visualization
from lia_workbench.record import _worker
def fail(*args, **kwargs):
    raise OSError('preview status unavailable')
visualization.atomic_json = fail
_worker.main()
""")
    monkeypatch.setattr(
        backend,
        "_worker_command",
        lambda *args: [sys.executable, str(script), *map(str, args)],
    )
    with wb.Recorder(tmp_path / "records.rrd", preview_dir=tmp_path) as recorder:
        recorder.log({"event": "step", "value": 42})
    assert list(wb.read_records(recorder.path))[0].data["value"] == 42


def test_preview_resumes_after_proxy_backpressure(tmp_path):
    from lia_workbench._live import is_alive

    run = wb.init(dir=tmp_path, review=False)
    path = run.dir / "visualization.json"
    status = json.loads(path.read_text())
    proxy = status["proxy_process"]["pid"]
    try:
        os.kill(proxy, signal.SIGSTOP)
        rng = np.random.default_rng(42)
        for _ in range(60):
            run.log(
                {
                    "event": "step",
                    "images": {"camera": rng.integers(0, 256, (640, 640, 3), np.uint8)},
                }
            )
            time.sleep(0.06)
        time.sleep(3)
        assert is_alive(status["process"])
        assert json.loads(path.read_text())["state"] != "failed"
        os.kill(proxy, signal.SIGCONT)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            current = json.loads(path.read_text())
            if current["processed"] == current["submitted"] - current["dropped"]:
                break
            time.sleep(0.05)
        assert current["processed"] == current["submitted"] - current["dropped"]
        assert current["dropped"] > 0
        run.log({"event": "resumed"})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if json.loads(path.read_text()).get("last_sequence") == 60:
                break
            time.sleep(0.05)
        assert json.loads(path.read_text())["last_sequence"] == 60
    finally:
        if is_alive(status["proxy_process"]):
            os.kill(proxy, signal.SIGCONT)
        run.finish()
    assert len(list(wb.read_records(run.path))) == 61


def test_hung_preview_drops_visibly_without_blocking_primary_record(tmp_path):
    run = wb.init(dir=tmp_path, review=False)
    status_path = run.dir / "visualization.json"
    deadline = time.monotonic() + 10
    status = {}
    while time.monotonic() < deadline:
        if status_path.exists():
            status = json.loads(status_path.read_text())
            if status.get("state") == "streaming":
                break
        time.sleep(0.02)
    try:
        assert status.get("state") == "streaming"
        assert status["process"]["pid"] != run._recorder._process.pid
        os.kill(status["process"]["pid"], signal.SIGSTOP)
        started = time.monotonic()
        for i in range(100):
            run.log(
                {
                    "event": "step",
                    "images": {"camera": np.full((16, 16, 3), i // 10, np.uint8)},
                    "extra": {"sensors": {"camera": {"sample_id": str(i // 10)}}},
                }
            )
        assert time.monotonic() - started < 0.5
    finally:
        run.finish()
    records = list(wb.read_records(run.path))
    assert len(records) == 100
    assert [record.data["images"]["camera"][0, 0, 0] for record in records] == [
        i // 10 for i in range(100)
    ]
    from rerun.chunk import RrdReader

    assert (
        sum(
            chunk.num_rows
            for chunk in RrdReader(run.path).stream()
            if "Image:buffer" in chunk.to_record_batch().schema.names
        )
        == 10
    )
    final = json.loads(status_path.read_text())
    assert final["dropped"] > 0
    assert final["state"] == "closed"
    from lia_workbench._live import is_alive

    assert not is_alive(final["process"])


def test_dead_preview_does_not_fail_recording_and_owner_death_cleans_proxy(tmp_path):
    from lia_workbench._live import is_alive

    run = wb.init(dir=tmp_path, review=False)
    status_path = run.dir / "visualization.json"
    status = json.loads(status_path.read_text())
    assert status["state"] == "streaming"
    os.kill(status["process"]["pid"], signal.SIGKILL)
    deadline = time.monotonic() + 2
    while is_alive(status["proxy_process"]) and time.monotonic() < deadline:
        time.sleep(0.02)
    try:
        assert not is_alive(status["proxy_process"])
        run.log({"event": "step", "value": 42})
    finally:
        run.finish()
    assert list(wb.read_records(run.path))[0].data["value"] == 42


def test_preview_process_group_exits_if_writer_dies_even_when_preview_is_stopped(
    tmp_path,
):
    from lia_workbench._live import is_alive

    run = wb.init(dir=tmp_path, review=False)
    status = json.loads((run.dir / "visualization.json").read_text())
    os.kill(status["process"]["pid"], signal.SIGSTOP)
    run._recorder._process.kill()
    run._recorder._process.wait(timeout=2)
    with pytest.raises(wb.RecordingError):
        run.finish()
    deadline = time.monotonic() + 2
    while (
        any(is_alive(status[k]) for k in ("process", "proxy_process"))
        and time.monotonic() < deadline
    ):
        time.sleep(0.02)
    try:
        assert not is_alive(status["process"])
        assert not is_alive(status["proxy_process"])
    finally:
        for key in ("process", "proxy_process"):
            if is_alive(status[key]):
                os.kill(status[key]["pid"], signal.SIGKILL)

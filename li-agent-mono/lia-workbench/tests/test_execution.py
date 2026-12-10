import time

import pytest

from lia_workbench.execution import Execution
from lia_workbench.history import History


def wait_for(execution, phases, timeout=8):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        status = execution.status()
        if status["phase"] in phases:
            return status
        time.sleep(0.02)
    raise AssertionError(execution.status())


def test_setup_start_finish_and_second_run_keep_history(tmp_path):
    execution = Execution(tmp_path, "mock_hold", config={"steps": 3, "interval": 0.01})
    try:
        execution.setup()
        ready = wait_for(execution, {"ready", "failed"})
        assert ready["phase"] == "ready"
        assert History(tmp_path).get(ready["run_id"])["state"] == "running"
        execution.start()
        result = wait_for(execution, {"finished", "failed"})
        assert result["phase"] == "finished" and result["cleanup_complete"] is True
        assert History(tmp_path).get(result["run_id"])["storage"] == "complete"
        execution.setup()
        second = wait_for(execution, {"ready", "failed"})
        assert second["run_id"] != ready["run_id"]
        execution.stop()
        stopped = wait_for(execution, {"cancelled", "failed"})
        assert stopped["phase"] == "cancelled" and stopped["cleanup_complete"] is True
        assert History(tmp_path).list()["total"] == 2
    finally:
        execution.close()


def test_python_experiment_cleanup_runs_on_cancel(tmp_path):
    source = tmp_path / "custom.py"
    source.write_text("""
from contextlib import contextmanager
import time
from pathlib import Path
@contextmanager
def experiment(config):
    def steps():
        while True:
            time.sleep(.01)
            yield {"value": 1}
    try:
        yield steps()
    finally:
        Path(config["receipt"]).write_text("closed")
""")
    receipt = tmp_path / "receipt"
    execution = Execution(
        tmp_path / "runs", str(source), config={"receipt": str(receipt)}
    )
    try:
        execution.setup()
        assert wait_for(execution, {"ready", "failed"})["phase"] == "ready"
        execution.start()
        wait_for(execution, {"running"})
        execution.stop()
        assert wait_for(execution, {"cancelled", "failed"})["phase"] == "cancelled"
        assert receipt.read_text() == "closed"
    finally:
        execution.close()


@pytest.mark.parametrize("failure", ["prepare", "iterate", "cleanup"])
def test_experiment_failures_preserve_record_and_cleanup_outcome(tmp_path, failure):
    source = tmp_path / "failure.py"
    source.write_text("""
from contextlib import contextmanager
@contextmanager
def experiment(config):
    if config["failure"] == "prepare":
        raise ValueError("prepare failed")
    def records():
        yield {"value": 1}
        if config["failure"] == "iterate":
            raise ValueError("iteration failed")
    try:
        yield records()
    finally:
        if config["failure"] == "cleanup":
            raise ValueError("cleanup failed")
""")
    execution = Execution(tmp_path / "runs", str(source), config={"failure": failure})
    try:
        execution.setup()
        status = wait_for(execution, {"ready", "failed"})
        if status["phase"] == "ready":
            execution.start()
        status = wait_for(execution, {"failed"})
        assert status["cleanup_complete"] is (failure == "iterate")
        history = History(tmp_path / "runs")
        assert history.get(status["run_id"])["storage"] == "complete"
        assert history.get(status["run_id"])["state"] == "failed"
        assert any(
            item["data"].get("event") == "execution_error"
            for item in history.records(status["run_id"])["items"]
        )
    finally:
        execution.close()


def test_blocked_experiment_is_bounded_without_status_polling(tmp_path):
    source = tmp_path / "blocked.py"
    source.write_text("""
from contextlib import contextmanager
import time
@contextmanager
def experiment(config):
    def records():
        time.sleep(30)
        yield {"unexpected": True}
    yield records()
""")
    execution = Execution(tmp_path / "runs", str(source), stop_timeout=0.15)
    try:
        execution.setup()
        wait_for(execution, {"ready"})
        execution.start()
        wait_for(execution, {"running"})
        execution.stop()
        time.sleep(0.5)
        rows = History(tmp_path / "runs").list()["items"]
        assert rows[0]["execution"]["phase"] == "lost"
        assert rows[0]["execution"]["cleanup_complete"] is False
        assert rows[0]["state"] == "unknown"
    finally:
        execution.close()


def test_worker_cleans_up_when_controller_process_disappears(tmp_path):
    import subprocess
    import sys

    script = tmp_path / "owner.py"
    script.write_text("""
import os
import time
from lia_workbench.execution import Execution
if __name__ == "__main__":
    execution = Execution("runs", "mock_hold")
    execution.setup()
    while execution.status()["phase"] == "preparing":
        time.sleep(.02)
    os._exit(0)
""")
    subprocess.run([sys.executable, str(script)], cwd=tmp_path, check=True, timeout=8)
    history = History(tmp_path / "runs")
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        rows = history.list()["items"]
        if rows and rows[0].get("execution", {}).get("phase") == "cancelled":
            break
        time.sleep(0.05)
    assert rows[0]["execution"]["phase"] == "cancelled"
    assert rows[0]["execution"]["cleanup_complete"] is True


def test_orphan_termination_survives_status_write_failure(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import multiprocessing
    import lia_workbench.execution as module

    context = multiprocessing.get_context("fork")
    blocked, owner_dead = context.Event(), context.Event()
    start, stop = context.Event(), context.Event()
    reader, writer = context.Pipe(duplex=False)
    original = module.atomic_json

    def persist(path, value):
        if value.get("phase") == "lost":
            raise OSError("disk unavailable")
        original(path, value)

    @contextmanager
    def experiment(config):
        def records():
            blocked.set()
            time.sleep(30)
            yield {}

        yield records()

    monkeypatch.setattr(module, "atomic_json", persist)
    monkeypatch.setattr(module, "is_alive", lambda owner: not owner_dead.is_set())
    monkeypatch.setattr(module, "_factory", lambda *args: experiment)
    start.set()
    process = context.Process(
        target=module._worker,
        args=(
            str(tmp_path),
            "blocked",
            {},
            "test",
            "orphan",
            start,
            stop,
            writer,
            {},
            0.15,
            None,
        ),
    )
    process.start()
    writer.close()
    try:
        assert blocked.wait(3)
        owner_dead.set()
        process.join(timeout=3)
        assert not process.is_alive()
        assert process.exitcode == 70
    finally:
        if process.is_alive():
            process.kill()
        process.join(timeout=3)
        process.close()
        reader.close()


def test_recording_stall_cleans_up_device_before_drain(tmp_path):
    source = tmp_path / "recording_stall.py"
    source.write_text("""
from contextlib import contextmanager
from pathlib import Path
import os
import signal
import time
import numpy as np
from lia_workbench.run import _get_run

class MockRobot:
    def stop(self, receipt):
        Path(receipt).write_text(str(time.monotonic()))

@contextmanager
def experiment(config):
    robot = MockRobot()
    def records():
        os.kill(_get_run()._recorder._process.pid, signal.SIGSTOP)
        for i in range(20):
            yield {"image": np.zeros((2048, 2048), np.uint8)}
    try:
        yield records()
    finally:
        robot.stop(config["receipt"])
""")
    receipt = tmp_path / "stopped"
    execution = Execution(
        tmp_path / "runs", str(source), config={"receipt": str(receipt)}, stop_timeout=8
    )
    try:
        execution.setup()
        assert wait_for(execution, {"ready", "failed"})["phase"] == "ready"
        started = time.monotonic()
        execution.start()
        deadline = started + 2
        while not receipt.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert receipt.exists()
        assert float(receipt.read_text()) - started < 2
        assert execution.status()["phase"] not in {"failed", "finished"}
        status = wait_for(execution, {"failed"})
        assert status["cleanup_complete"] is True
        assert "pending" in status["error"]
        assert History(tmp_path / "runs").get(status["run_id"])["storage"] != "complete"
    finally:
        execution.close()

import json
import time

import lia_workbench as wb
from lia_workbench.history import History


def wait_review(run):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        value = History(run.dir.parent).review(run.id)
        if value["status"] and value["status"]["state"] in ("complete", "failed"):
            return value
        time.sleep(0.02)
    raise AssertionError("review did not finish")


def test_sdk_finish_starts_review_in_an_independent_process(tmp_path):
    run = wb.init(dir=tmp_path, review=True)
    wb.log({"event": "stop", "confirmed": True})
    wb.finish()
    result = wait_review(run)
    assert result["status"]["state"] == "complete"
    assert result["summary"]["outcomes"]["stop_confirmed"] is True
    assert json.loads((run.dir / "run.json").read_text())["state"] == "finished"


def test_export_failure_keeps_run_result_and_summary(tmp_path):
    import numpy as np

    run = wb.init(dir=tmp_path, review={"videos": True})
    wb.log(
        {
            "event": "step",
            "observation": {"images": {"depth": np.zeros((3, 3), np.uint16)}},
        }
    )
    wb.finish()
    result = wait_review(run)
    assert result["status"]["state"] == "failed"
    assert result["summary"]["outcomes"]["execution"] == "finished"
    assert json.loads((run.dir / "run.json").read_text())["state"] == "finished"


def test_slow_review_does_not_delay_finish(tmp_path, monkeypatch):
    import subprocess
    import sys

    run = wb.init(dir=tmp_path, review=True)
    wb.log({"value": 1})
    original = subprocess.Popen
    wrapper = tmp_path / "delayed_review.py"
    wrapper.write_text(
        "import runpy,sys,time\ntime.sleep(2)\nsys.argv=['lia_workbench.review',*sys.argv[1:]]\nrunpy.run_module('lia_workbench.review',run_name='__main__')\n"
    )

    def delayed(command, *args, **kwargs):
        if command[:3] == [sys.executable, "-m", "lia_workbench.review"]:
            command = [sys.executable, str(wrapper), *command[3:]]
        return original(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", delayed)
    started = time.monotonic()
    wb.finish()
    assert time.monotonic() - started < 1.0
    assert History(tmp_path).review(run.id)["status"]["state"] == "pending"
    assert wait_review(run)["status"]["state"] == "complete"


def test_execution_review_reads_final_cleanup_and_outcome(tmp_path):
    from lia_workbench.execution import Execution

    execution = Execution(tmp_path, "mock_hold", config={"steps": 2, "interval": 0.01})
    try:
        execution.setup()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            status = execution.status()
            if status["phase"] == "ready":
                execution.start()
            if status["phase"] == "finished":
                break
            time.sleep(0.02)
        assert status["phase"] == "finished"
        while time.monotonic() < deadline:
            review = History(tmp_path).review(status["run_id"])
            if review["status"] and review["status"]["state"] in ("complete", "failed"):
                break
            time.sleep(0.02)
        assert review["status"]["state"] == "complete"
        assert review["summary"]["outcomes"]["execution"] == "finished"
        assert review["summary"]["outcomes"]["cleanup_complete"] is True
    finally:
        execution.close()

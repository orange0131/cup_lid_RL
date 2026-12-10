import json

import numpy as np
import pytest

import lia_workbench as wb
from lia_workbench.review import build_review, read_events


def test_old_run_review_separates_outcomes_and_indexes_events(tmp_path):
    run = wb.init(dir=tmp_path, name="old-run", review=False)
    wb.log({"event": "stage_started", "stage": "approach"})
    wb.log(
        {
            "event": "step",
            "action": np.array([1.0, 2.0]),
            "observation": {
                "state": {"joint_pos": np.array([0.9, 1.9])},
                "images": {"cam0": np.zeros((8, 8, 3), np.uint8)},
                "image_times": {"cam0": 10},
                "state_time": 12,
                "extra": {"clock_id": "sim"},
            },
            "controller_seconds": 0.25,
        }
    )
    wb.log({"event": "stage_completed", "stage": "approach"})
    wb.log({"event": "stage_started", "stage": "cut"})
    wb.log(
        {
            "event": "lemon_cut_result",
            "sequence_complete": False,
            "physical_success": None,
        }
    )
    wb.log({"event": "stop", "confirmed": True})
    wb.finish(exit_code=1)
    (run.dir / "execution.json").write_text(
        json.dumps({"phase": "failed", "cleanup_complete": True})
    )
    summary = build_review(run.dir)
    assert summary["state"] == "complete"
    assert summary["outcomes"] == {
        "execution": "failed",
        "sequence_complete": False,
        "physical_success": None,
        "stop_confirmed": True,
        "cleanup_complete": True,
        "storage": "complete",
    }
    assert summary["counts"]["records"] == 6
    assert summary["counts"]["steps"] == 1
    assert [s["status"] for s in summary["stages"]] == ["completed", "unfinished"]
    assert summary["timings"]["controller_seconds"]["mean"] == 0.25
    assert summary["cameras"]["cam0"]["samples"] == 1
    run.path.rename(run.path.with_suffix(".hidden"))
    page = read_events(run.dir, event="step", limit=1)
    assert page["items"][0]["sequence"] == 1
    assert page["items"][0]["data"]["action"] == [1.0, 2.0]
    assert page["items"][0]["data"]["observation"]["images"]["cam0"]["shape"] == [
        8,
        8,
        3,
    ]
    assert not page["has_more"]


def test_partial_review_reports_verified_prefix_and_strict_reader_rejects_it(tmp_path):
    from lia_workbench.record.rrd import Writer
    from lia_workbench.record.types import Record

    directory = tmp_path / "partial-run"
    directory.mkdir()
    path = directory / "records.rrd.partial"
    writer = Writer(path, {})
    writer.write(Record({"event": "stage_started", "stage": "cut"}, 0, 100))
    writer.write(Record({"event": "step"}, 1, 200))
    writer.close({}, True)
    summary = build_review(directory, partial=True)
    assert summary["outcomes"]["storage"] == "partial"
    assert summary["storage"]["validated_records"] == 2
    assert summary["storage"]["error"]
    assert summary["outcomes"]["physical_success"] is None
    assert summary["stages"][0]["status"] == "unfinished"
    with pytest.raises(wb.RecordingError):
        list(wb.read_records(path))


def test_inspect_cli_queries_existing_review(tmp_path, capsys):
    from lia_workbench.cli import main

    run = wb.init(dir=tmp_path, review=False)
    wb.log({"event": "stop", "confirmed": False})
    wb.finish()
    assert main(["review", str(run.dir)]) == 0
    capsys.readouterr()
    assert main(["inspect", str(run.dir), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcomes"]["stop_confirmed"] is False
    assert main(["inspect", str(run.dir), "--events", "--event", "stop", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["items"][0]["data"]["confirmed"] is False


def test_crashed_execution_is_lost_not_still_running(tmp_path):
    run = wb.init(dir=tmp_path, review=False)
    wb.log({"value": 1})
    wb.finish()
    (run.dir / "execution.json").write_text(
        json.dumps({"phase": "running", "process": None})
    )
    summary = build_review(run.dir)
    assert summary["outcomes"]["execution"] == "lost"
    assert summary["outcomes"]["cleanup_complete"] is None
    assert summary["outcomes"]["physical_success"] is None


def test_partial_review_stops_before_incomplete_native_record(tmp_path):
    from lia_workbench.record.rrd import Writer
    from lia_workbench.record.types import Record
    import rerun as rr

    directory = tmp_path / "corrupt"
    directory.mkdir()
    path = directory / "records.rrd.partial"
    writer = Writer(path, {})
    writer.write(Record({"event": "first"}, 0, 1))
    writer.recording.set_time("sequence", sequence=1)
    writer.recording.log(
        "/lia/records", rr.AnyValues(**{"lia.kind": ["dict"], "lia.keys": [["data"]]})
    )
    writer.count = 2
    writer.close({}, True)
    summary = build_review(directory, partial=True)
    assert summary["storage"]["validated_records"] == 1
    assert summary["storage"]["state"] == "partial"
    assert "invalid record fields" in summary["storage"]["error"]
    assert [r["data"]["event"] for r in read_events(directory)["items"]] == ["first"]


def test_concurrent_rebuild_keeps_published_events_readable(tmp_path, monkeypatch):
    import threading
    import lia_workbench.review as review

    run = wb.init(dir=tmp_path, review=False)
    wb.log({"event": "stop", "confirmed": True})
    wb.finish()
    build_review(run.dir)
    entered, release = threading.Event(), threading.Event()
    original = review.read_records

    def delayed(path):
        entered.set()
        assert release.wait(5)
        yield from original(path)

    monkeypatch.setattr(review, "read_records", delayed)
    errors = []

    def build():
        try:
            build_review(run.dir)
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=build)
    thread.start()
    try:
        assert entered.wait(5)
        with pytest.raises(RuntimeError, match="already being generated"):
            build_review(run.dir)
        assert read_events(run.dir)["items"][0]["data"]["confirmed"] is True
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not errors


def test_step_operations_are_aggregated_without_flooding_stage_summary(tmp_path):
    run = wb.init(dir=tmp_path, review=False)
    wb.log({"event": "stage_started", "stage": "cut"})
    for i in range(3):
        wb.log({"event": "action_started", "operation_id": str(i), "env_step": i})
        wb.log(
            {
                "event": "action_completed",
                "operation_id": str(i),
                "env_step": i,
                "duration_seconds": 0.1,
            }
        )
    wb.log({"event": "controller_started", "operation_id": "unfinished", "env_step": 4})
    wb.finish()
    summary = build_review(run.dir)
    assert len(summary["stages"]) == 2
    assert summary["operation_counts"]["action_completed"] == 3
    assert summary["timings"]["action_operation_seconds"]["count"] == 3
    assert len(read_events(run.dir, event="action_completed")["items"]) == 3

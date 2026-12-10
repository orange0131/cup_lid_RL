import numpy as np
import pytest
import lia_workbench as wb
from lia_workbench.history import History


def test_history_polling_reuses_metadata_until_recording_changes(tmp_path, monkeypatch):
    import lia_workbench.history as module

    run = wb.init(dir=tmp_path, review=False)
    run.finish()
    original, calls = module.read_metadata, []

    def read(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(module, "read_metadata", read)
    history = History(tmp_path)
    history.list()
    history.get(run.id)
    history.file(run.id)
    assert len(calls) == 1
    run.path.write_bytes(b"corrupt")
    assert history.get(run.id)["storage"] == "invalid"
    assert len(calls) == 2


def test_history_discovers_running_and_completed_external_run(tmp_path):
    history = History(tmp_path)
    run = wb.init(project="grasp", name="trial", dir=tmp_path)
    try:
        wb.log({"score": 0.75, "depth": np.array([[0, 1000], [2000, 3000]], np.uint16)})
        item = history.get(run.id)
        assert item["name"] == "trial" and item["state"] == "running"
        assert item["storage"] == "partial"
    finally:
        wb.finish()
    history = History(tmp_path)
    assert history.list(project="grasp")["total"] == 1
    item = history.get(run.id)
    assert item["state"] == "finished" and item["storage"] == "complete"
    records = history.records(run.id)
    assert records["items"][0]["data"]["score"] == 0.75
    depth = records["items"][0]["data"]["depth"]
    assert depth["shape"] == [2, 2] and depth["dtype"] == "uint16"
    assert depth["preview"] == [[0, 1000], [2000, 3000]]
    assert history.file(run.id) == run.path
    np.testing.assert_array_equal(
        next(wb.read_records(run.path)).data["depth"], [[0, 1000], [2000, 3000]]
    )


def test_history_rejects_arbitrary_paths(tmp_path):
    history = History(tmp_path)
    for value in ("../secret", "/etc/passwd", "missing"):
        with pytest.raises(KeyError):
            history.get(value)


def test_history_rebuilds_without_manifest_and_keeps_failed_outcome(tmp_path):
    run = wb.init(dir=tmp_path, name="failed-evaluation")
    wb.log({"metric": 2.0})
    wb.finish(exit_code=2)
    (run.dir / "run.json").unlink()
    history = History(tmp_path)
    assert history.get(run.id)["state"] == "failed"
    assert history.get(run.id)["storage"] == "complete"
    assert history.series(run.id, field="metric")["points"] == [
        {"sequence": 0, "step": 0, "value": 2.0}
    ]


def test_history_never_follows_record_symlink(tmp_path):
    run = wb.init(dir=tmp_path)
    wb.finish()
    original = run.path.read_bytes()
    outside = tmp_path.parent / f"outside-{run.id}.mcap"
    outside.write_bytes(original)
    run.path.unlink()
    run.path.symlink_to(outside)
    try:
        assert History(tmp_path).get(run.id)["storage"] != "complete"
        with pytest.raises(ValueError):
            History(tmp_path).file(run.id)
    finally:
        outside.unlink()


def test_bad_disposable_manifests_do_not_hide_other_runs(tmp_path):
    run = wb.init(dir=tmp_path)
    wb.log({"score": 1})
    wb.finish()
    (run.dir / "run.json").write_text("[]")
    (run.dir / "execution.json").write_text('"broken"')
    history = History(tmp_path)
    assert history.list()["items"][0]["id"] == run.id
    assert history.get(run.id)["storage"] == "complete"


def test_history_preserves_failure_after_final_file_publication(tmp_path, monkeypatch):
    import sys
    import lia_workbench.record.recorder as backend

    script = tmp_path / "failed_unlink.py"
    script.write_text("""
from pathlib import Path
from lia_workbench.record import _worker
original = Path.unlink
def unlink(path, *args, **kwargs):
    if path.name == 'records.rrd.partial':
        raise OSError('cannot remove partial file')
    return original(path, *args, **kwargs)
Path.unlink = unlink
_worker.main()
""")
    monkeypatch.setattr(
        backend,
        "_worker_command",
        lambda *args: [sys.executable, str(script), *map(str, args)],
    )
    run = wb.init(dir=tmp_path)
    wb.log({"score": 1})
    with pytest.raises(wb.RecordingError):
        run.finish()
    assert run.state == "failed"
    item = History(tmp_path).get(run.id)
    assert item["state"] == "failed"
    assert "cannot remove partial file" in item["error"]
    assert item["storage"] == "complete"

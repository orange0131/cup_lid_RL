import os
from pathlib import Path
import subprocess
import sys

import pytest
import lia_workbench as wb


@pytest.fixture(autouse=True)
def clean_session():
    yield
    try:
        wb.finish()
    except wb.RecordingError:
        pass


def test_init_log_finish_owns_files_config_and_steps(tmp_path):
    config = {"seed": 42}
    run = wb.init(project="grasp", name="eval", config=config, dir=tmp_path)
    config["seed"] = 0
    wb.log({"score": 0.8})
    run.log({"score": 0.9}, step=10)
    wb.log({"score": 0.7}, step=2)
    wb.log({"score": 1.0})
    assert run.config == {"seed": 42} and run.state == "running"
    assert run.dir.parent == tmp_path and run.path == run.dir / "records.rrd"
    wb.finish()
    assert run.state == "finished" and run.path.exists()
    records = list(wb.read_records(run.path))
    assert [r.step for r in records] == [0, 10, 2, 11]
    assert [r.sequence for r in records] == [0, 1, 2, 3]
    metadata = wb.read_metadata(run.path)
    assert metadata["metadata"]["run"]["id"] == run.id
    assert metadata["metadata"]["run"]["project"] == "grasp"
    assert metadata["metadata"]["run"]["config"] == {"seed": 42}
    assert metadata["completion"]["exit_code"] == 0
    wb.finish()
    run.finish()
    with pytest.raises(RuntimeError, match="init"):
        wb.log({"late": 1})
    with pytest.raises(RuntimeError, match="finished"):
        run.log({"late": 1})


def test_duplicate_init_never_silently_replaces_active_run(tmp_path):
    first = wb.init(dir=tmp_path)
    with pytest.raises(RuntimeError, match="finish"):
        wb.init(dir=tmp_path)
    assert len(list(tmp_path.iterdir())) == 1
    first.finish()
    second = wb.init(dir=tmp_path)
    assert second.id != first.id and second.path != first.path
    second.finish(exit_code=2)
    assert second.state == "failed"
    assert wb.read_metadata(second.path)["completion"]["exit_code"] == 2
    assert list(wb.read_records(second.path)) == []


def test_default_run_records_three_cameras_and_full_head_depth(tmp_path):
    import numpy as np

    images = {
        "cam0": np.full((800, 1280, 3), 23, np.uint8),
        "cam1": np.full((480, 640, 3), 47, np.uint8),
        "cam2": np.full((480, 640, 3), 89, np.uint8),
    }
    depth = np.full((800, 1280, 1), 0.75, np.float32)
    assert sum(image.nbytes for image in images.values()) + depth.nbytes > 8 * 1024**2
    run = wb.init(dir=tmp_path, review=False)
    run.log({"observation": {"images": images, "state": {"head_depth": depth}}})
    run.finish()
    observation = next(wb.read_records(run.path)).data["observation"]
    for key, image in images.items():
        np.testing.assert_array_equal(observation["images"][key], image)
    np.testing.assert_array_equal(observation["state"]["head_depth"], depth)


def test_default_directory_uses_lia_home_without_robot_package(tmp_path, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    run = wb.init()
    assert run.dir.parent == tmp_path / "home" / "runs"
    run.finish()


def test_recording_failure_is_visible_and_does_not_block_next_run(tmp_path):
    run = wb.init(dir=tmp_path, max_pending_bytes=1)
    with pytest.raises(wb.RecordingError, match="pending"):
        wb.log({"value": 1})
    with pytest.raises(wb.RecordingError, match="pending"):
        wb.finish()
    assert run.state == "failed" and not run.path.exists()
    replacement = wb.init(dir=tmp_path)
    replacement.finish()


@pytest.mark.parametrize("exit_code", [0, 2])
def test_interrupted_finish_keeps_cleanup_owner_and_original_outcome(
    tmp_path, monkeypatch, exit_code
):
    from lia_workbench.run import _finish_at_exit

    run = wb.init(dir=tmp_path)
    wb.log({"accepted": 1})
    original = run._recorder._process.wait
    interrupted = False

    def interrupt_once(*args, **kwargs):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        original(*args, **kwargs)

    monkeypatch.setattr(run._recorder._process, "wait", interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        run.finish(exit_code=exit_code)
    with pytest.raises(RuntimeError, match="finish"):
        wb.init(dir=tmp_path)
    _finish_at_exit()
    assert run.state == ("finished" if exit_code == 0 else "failed")
    assert next(wb.read_records(run.path)).data == {"accepted": 1}
    assert wb.read_metadata(run.path)["completion"]["exit_code"] == exit_code


def test_automatic_exit_drains_data_without_claiming_task_success(tmp_path):
    code = """
import lia_workbench as wb
run = wb.init(dir='runs')
wb.log({'score': 1})
print(run.path, flush=True)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    path = Path(result.stdout.strip())
    assert path.exists()
    assert list(wb.read_records(path))[0].data == {"score": 1}
    completion = wb.read_metadata(path)["completion"]
    assert completion["exit_code"] is None and completion["state"] == "closed"


def test_automatic_exit_does_not_mask_original_exception(tmp_path):
    code = """
import lia_workbench as wb
run = wb.init(dir='runs')
wb.log({'score': 1})
print(run.path, flush=True)
raise ValueError('evaluation failed')
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode != 0 and "evaluation failed" in result.stderr
    path = Path(result.stdout.strip())
    assert wb.read_metadata(path)["completion"]["exit_code"] is None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is Unix-only")
def test_fork_cannot_write_or_finish_parent_run_but_can_start_its_own(tmp_path):
    code = """
import os
import lia_workbench as wb
parent = wb.init(dir='runs')
pid = os.fork()
if pid == 0:
    try:
        for operation in (lambda: parent.log({'child': 1}), parent.finish):
            try:
                operation()
                raise AssertionError('inherited Run accepted')
            except RuntimeError as error:
                assert 'process' in str(error)
        child = wb.init(dir='runs')
        wb.log({'child': 1})
        wb.finish()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(2)
    os._exit(0)
assert os.waitpid(pid, 0)[1] == 0
wb.log({'parent': 1})
wb.finish()
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True, timeout=20)
    paths = list((tmp_path / "runs").glob("*/records.rrd"))
    assert len(paths) == 2
    assert sorted(tuple(next(wb.read_records(path)).data) for path in paths) == [
        ("child",),
        ("parent",),
    ]


def test_concurrent_run_submission_latches_recording_failure(tmp_path):
    import threading
    import time

    run = wb.init(dir=tmp_path)
    held, release = threading.Event(), threading.Event()

    def hold():
        with run._lock:
            held.set()
            release.wait(2)

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert held.wait(1)
        started = time.monotonic()
        with pytest.raises(wb.RecordingError):
            run.log({"rejected": 1})
        assert time.monotonic() - started < 0.1
    finally:
        release.set()
        thread.join(timeout=2)
    with pytest.raises(wb.RecordingError):
        run.log({"later": 1})
    with pytest.raises(wb.RecordingError):
        run.finish()
    assert run.state == "failed" and not run.path.exists()

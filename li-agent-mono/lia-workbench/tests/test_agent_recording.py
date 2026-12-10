import threading

import pytest

from lia_workbench.agent.recording import EventRecorder


def test_full_queue_close_drains_accepted_events_and_finishes_once(
    tmp_path, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    logged, finished = [], []

    class Run:
        id = "test"
        path = tmp_path / "records.rrd"
        dir = tmp_path

        def __init__(self, **kwargs):
            pass

        def log(self, event):
            entered.set()
            assert release.wait(3)
            logged.append(event)

        def finish(self, code):
            finished.append(code)
            self.path.touch()

    monkeypatch.setattr("lia_workbench.agent.recording.Run", Run)
    recorder = EventRecorder(tmp_path, "bounded", capacity=1)
    recorder.submit({"value": 1})
    assert entered.wait(2)
    recorder.submit({"value": 2})
    with pytest.raises(RuntimeError, match="capacity"):
        recorder.submit({"value": 3})
    closer = threading.Thread(target=recorder.close)
    closer.start()
    release.set()
    closer.join(3)
    assert not closer.is_alive() and not recorder._thread.is_alive()
    assert logged == [{"value": 1}, {"value": 2}]
    assert finished == [1] and recorder.status()["state"] == "failed"

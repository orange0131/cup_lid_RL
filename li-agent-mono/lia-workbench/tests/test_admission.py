import pytest

from lia_workbench.agent.admission import AdmissionStore, Conflict


def test_durable_request_identity_rejects_replay_after_restart(tmp_path):
    store = AdmissionStore(tmp_path / "control.sqlite")
    first, created = store.accept("alice", "session1", "move", "key", {"target": [1]})
    assert created
    same, created = store.accept("alice", "session1", "move", "key", {"target": [1]})
    assert same["operation_id"] == first["operation_id"] and not created
    with pytest.raises(Conflict):
        store.accept("alice", "session1", "move", "key", {"target": [2]})
    store.close()
    restarted = AdmissionStore(tmp_path / "control.sqlite")
    previous, created = restarted.accept(
        "alice", "session1", "move", "key", {"target": [1]}
    )
    assert not created
    assert previous["state"] == "unknown"
    assert previous["operation_id"] == first["operation_id"]
    assert restarted.get(first["operation_id"], "bob") is None
    restarted.close()


def test_second_service_cannot_mark_live_admissions_lost(tmp_path):
    store = AdmissionStore(tmp_path / "control.sqlite")
    operation, _ = store.accept("alice", "live", "prepare", "key", {})
    with pytest.raises(BlockingIOError):
        AdmissionStore(tmp_path / "control.sqlite")
    assert store.get(operation["operation_id"], "alice")["state"] == "accepted"
    store.close()

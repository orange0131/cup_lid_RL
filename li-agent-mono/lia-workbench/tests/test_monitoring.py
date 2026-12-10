import pytest

from lia_workbench.agent.monitor.projection import Monitor, EventConflict


class Sink:
    id = "recording"

    def __init__(self):
        self.events = []

    def submit(self, event):
        self.events.append(event)

    def status(self):
        return {"state": "recording", "durable_complete": False}

    def close(self):
        pass


def external(identity, seq, **changes):
    return dict(
        schema_version=1,
        source="synthetic-b",
        source_instance_id="test",
        source_session_id="task",
        source_event_id=identity,
        source_sequence=seq,
        type="task.status",
        timestamp=None,
        correlation={},
        data={"status": "running"},
        **changes,
    )


def test_replaceable_sources_deduplicate_and_preserve_order_and_unknown_extensions():
    sink = Sink()
    monitor = Monitor(lambda _: sink, capacity=3)
    scopes = [
        {
            "source": "synthetic-b",
            "source_instance_id": "test",
            "source_session_id": "task",
        }
    ]
    first = external("two", 2)
    receipt = monitor.ingest([first], "observer", scopes)
    assert receipt["persisted"] is False
    assert monitor.ingest([first], "observer", scopes)["duplicates"]
    with pytest.raises(EventConflict):
        monitor.ingest([{**first, "data": {"status": "completed"}}], "observer", scopes)
    monitor.ingest([external("one", 1)], "observer", scopes)
    monitor.ingest(
        [
            {
                **external("unknown", 3),
                "type": "vendor.unsupported",
                "extensions": {"synthetic-b": {"status": "completed"}},
            }
        ],
        "observer",
        scopes,
    )
    snapshot = monitor.snapshot("observer")
    assert snapshot["sources"][0]["status"] == "running"
    assert snapshot["sources"][0]["source_sequence"] == 2
    assert len(sink.events) == 3
    with pytest.raises(PermissionError):
        monitor.ingest([{**external("evil", 4), "source": "lia"}], "observer", scopes)
    with pytest.raises(ValueError):
        monitor.ingest([{**external("v2", 4), "schema_version": 2}], "observer", scopes)
    monitor.ingest([external("four", 4)], "observer", scopes)
    assert monitor.events("observer", after=0)["gap"] is True


def test_recovery_rebuilds_dedup_and_projection_from_native_record(tmp_path):
    from lia_workbench.agent.recording import EventRecorder
    from lia_workbench.record import read_records

    sink = EventRecorder(tmp_path, "external")
    scopes = [
        {
            "source": "synthetic-b",
            "source_instance_id": "test",
            "source_session_id": "task",
        }
    ]
    monitor = Monitor(lambda _: sink)
    event = external("recover", 7)
    monitor.ingest([event], "observer", scopes)
    monitor.close()
    saved = [
        record.data["envelope"]
        for record in read_records(sink.run.path)
        if record.data.get("event") == "harness.event"
    ]
    recovered = Monitor(lambda _: Sink(), recovered=saved)
    assert recovered.ingest([event], "observer", scopes)["duplicates"]
    assert recovered.snapshot("observer")["sources"][0]["status"] == "running"


def test_credentials_are_filtered_before_recording_and_source_owner_is_immutable():
    sink = Sink()
    monitor = Monitor(lambda _: sink)
    scopes = [{"source": "*", "source_instance_id": "*", "source_session_id": "*"}]
    event = {
        **external("secret", 1),
        "data": {
            "status": "running",
            "api_key": "key-secret",
            "serialized": '{"password":"json-secret"}',
            "text": "Bearer private-value",
        },
        "extensions": {"synthetic-b": {"password": "password-secret"}},
    }
    monitor.ingest([event], "alice", scopes)
    saved = sink.events[0]["envelope"]
    assert saved["data"]["api_key"] == "[redacted]"
    assert "json-secret" not in saved["data"]["serialized"]
    assert saved["data"]["text"] == "Bearer [redacted]"
    assert saved["extensions"]["synthetic-b"]["password"] == "[redacted]"
    recovered = Monitor(lambda _: Sink(), recovered=[saved])
    assert recovered.ingest([event], "alice", scopes)["duplicates"]
    with pytest.raises(EventConflict):
        recovered.ingest([{**event, "data": {"api_key": "changed"}}], "alice", scopes)
    with pytest.raises(PermissionError):
        monitor.ingest([external("new", 2)], "bob", scopes)
    assert not monitor.snapshot("bob")["sources"]


def test_independent_fields_converge_out_of_order_and_external_links_never_replace_lia():
    scopes = [{"source": "*", "source_instance_id": "*", "source_session_id": "*"}]
    monitor = Monitor(lambda _: Sink())
    monitor.ingest(
        [
            external("start", 1),
            {
                **external("progress", 3),
                "type": "task.progress",
                "data": {"stage": "finishing"},
            },
            {**external("end", 2), "data": {"status": "completed"}},
        ],
        "alice",
        scopes,
    )
    source = monitor.snapshot("alice")["sources"][0]
    assert (
        source["status"] == "completed" and source["progress"]["stage"] == "finishing"
    )
    assert source["field_sequences"] == {"status": 2, "progress": 3}
    monitor.native(
        dict(
            event="tool.completed",
            principal="alice",
            call_id="call",
            operation_id="actual",
        )
    )
    monitor.ingest(
        [
            {
                **external("claim", 4),
                "type": "tool.result",
                "correlation": {
                    "call_id": "call",
                    "tool_call_id": "external",
                    "operation_id": "false",
                },
            }
        ],
        "alice",
        scopes,
    )
    assert monitor.snapshot("alice")["calls"][0]["operation_id"] == "actual"


def test_recorder_startup_does_not_lock_projection_and_loss_allows_snapshot_resume():
    import threading

    entered, release = threading.Event(), threading.Event()

    def factory(_):
        entered.set()
        assert release.wait(5)
        return Sink()

    monitor = Monitor(factory)
    scopes = [{"source": "*", "source_instance_id": "*", "source_session_id": "*"}]
    writer = threading.Thread(
        target=lambda: monitor.ingest([external("first", 1)], "alice", scopes)
    )
    writer.start()
    try:
        assert entered.wait(3)
        assert monitor.snapshot("alice")["cursor"] == 0
        monitor.native(
            dict(event="tool.completed", principal="alice", call_id="native")
        )
        assert monitor.snapshot("alice")["cursor"] == 1
    finally:
        release.set()
        writer.join(5)
    with monitor._lock:
        dropped = threading.Thread(
            target=lambda: monitor.native(
                dict(event="tool.completed", principal="alice")
            )
        )
        dropped.start()
        dropped.join(2)
    snapshot = monitor.snapshot("alice")
    assert snapshot["projection_dropped"] == 1
    page = monitor.events("alice", after=snapshot["cursor"])
    assert not page["gap"] and page["projection_dropped"] == 1
    monitor.native(dict(event="tool.completed", principal="alice", call_id="next"))
    assert len(monitor.events("alice", after=snapshot["cursor"])["events"]) == 1


def test_full_identity_capacity_still_acknowledges_duplicate_retransmission():
    monitor = Monitor(lambda _: Sink())
    scopes = [{"source": "*", "source_instance_id": "*", "source_session_id": "*"}]
    event = external("known", 1)
    monitor.ingest([event], "alice", scopes)
    monitor._dedup.update(
        {("synthetic-b", "test", "task", str(i)): "digest" for i in range(99999)}
    )
    assert monitor.ingest([event], "alice", scopes)["duplicates"]
    with pytest.raises(RuntimeError, match="capacity"):
        monitor.ingest([external("new", 2)], "alice", scopes)

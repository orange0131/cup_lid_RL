import time

from lia_robots.daemon.config import RobotInstance
from lia_robots.daemon.supervisor import RobotDaemon
from lia_workbench.agent.config import AgentConfig, RobotConfig
from lia_workbench.agent.composition import create_application


def wait_operation(app, operation_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        result = app.call("operation_status", {"operation_id": operation_id}, "alice")
        if result["state"] not in ("accepted", "running"):
            return result
        time.sleep(0.05)
    raise AssertionError("operation did not finish")


def test_application_is_independent_idempotent_and_session_scoped(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    endpoint = "unix://" + str(tmp_path / "daemon.sock")
    with RobotDaemon({"mock": RobotInstance("lia_mock")}, endpoint=endpoint):
        config = AgentConfig(
            root=tmp_path / "records", endpoint=endpoint, robots={"mock": RobotConfig()}
        )
        with create_application(config) as app:
            opened = app.call("control_open", {"robot_id": "mock"}, "alice")
            session = opened["session_id"]
            denied = app.call("control_status", {"session_id": session}, "bob")
            assert denied["error"]["code"] == "not_found"
            args = {"session_id": session, "request_key": "prepare"}
            prepare = app.call("control_prepare", args, "alice")
            assert wait_operation(app, prepare["operation_id"])["state"] == "succeeded"
            assert (
                app.call("control_prepare", args, "alice")["operation_id"]
                == prepare["operation_id"]
            )
            args = dict(
                session_id=session,
                request_key="move",
                group="arm",
                targets={"shoulder": 0.08, "elbow": -0.04},
            )
            move = app.call("robot_move_joints", args, "alice")
            result = wait_operation(app, move["operation_id"])
            assert result["state"] == "succeeded" and result["feedback_reached"]
            assert result["task_success"] is None
            assert (
                app.call("robot_move_joints", args, "alice")["operation_id"]
                == move["operation_id"]
            )
            args["targets"] = {"shoulder": 0, "elbow": 0}
            assert (
                app.call("robot_move_joints", args, "alice")["error"]["code"]
                == "conflict"
            )
            closed = app.call("control_close", {"session_id": session}, "alice")
            assert closed["stop_confirmed"] and closed["released"]
            assert (
                app.call(
                    "control_prepare",
                    {"session_id": session, "request_key": "late"},
                    "alice",
                )["error"]["code"]
                == "closed"
            )
        with create_application(config) as restarted:
            assert (
                restarted.call(
                    "operation_status", {"operation_id": move["operation_id"]}, "alice"
                )["state"]
                == "succeeded"
            )


def test_cancel_during_control_process_startup_prevents_reset(tmp_path):
    import threading
    from lia_workbench.agent.application import RobotApplication
    from lia_workbench.agent.admission import AdmissionStore
    from lia_workbench.agent.recording import EventRecorder
    from lia_workbench.agent.composition import RobotdCatalog

    entered, release = threading.Event(), threading.Event()
    effects = []

    class DelayedControl:
        def __init__(self, *args, **kwargs):
            entered.set()
            assert release.wait(5)

        def request(self, method, args, **kwargs):
            effects.append(method)
            return {}

        def status(self):
            return {"phase": "open", "stop_confirmed": None}

        def renew(self):
            pass

        def close(self):
            return {"phase": "closed", "released": True}

    config = AgentConfig(
        root=tmp_path, endpoint="unix:///absent", robots={"mock": RobotConfig()}
    )
    with RobotApplication(
        config,
        admissions=AdmissionStore(tmp_path / "control.sqlite"),
        recording=EventRecorder(tmp_path, "calls"),
        control_factory=DelayedControl,
        catalog=RobotdCatalog(config),
    ) as app:
        session = app.call("control_open", {"robot_id": "mock"}, "alice")["session_id"]
        operation = app.call(
            "control_prepare", dict(session_id=session, request_key="prepare"), "alice"
        )
        try:
            assert entered.wait(5)
            app.call(
                "operation_cancel", {"operation_id": operation["operation_id"]}, "alice"
            )
        finally:
            release.set()
        result = wait_operation(app, operation["operation_id"])
        assert result["state"] == "cancelled"
        assert "prepare" not in effects


def test_stop_before_prepare_does_not_invalidate_future_preparation(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    endpoint = "unix://" + str(tmp_path / "daemon.sock")
    config = AgentConfig(
        root=tmp_path / "records", endpoint=endpoint, robots={"mock": RobotConfig()}
    )
    with (
        RobotDaemon({"mock": RobotInstance("lia_mock")}, endpoint=endpoint),
        create_application(config) as app,
    ):
        session = app.call("control_open", {"robot_id": "mock"}, "alice")["session_id"]
        app.call("robot_stop", {"session_id": session}, "alice")
        operation = app.call(
            "control_prepare",
            {"session_id": session, "request_key": "prepare"},
            "alice",
        )
        result = wait_operation(app, operation["operation_id"])
        assert result["state"] == "succeeded", result


def test_distinct_robots_are_independent_and_same_robot_contention_is_rejected(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    endpoint = "unix://" + str(tmp_path / "daemon.sock")
    robots = {name: RobotConfig() for name in ("one", "two")}
    config = AgentConfig(root=tmp_path / "records", endpoint=endpoint, robots=robots)
    with (
        RobotDaemon(
            {name: RobotInstance("lia_mock") for name in robots}, endpoint=endpoint
        ),
        create_application(config) as app,
    ):
        sessions = {
            name: app.call("control_open", {"robot_id": name}, "alice")["session_id"]
            for name in robots
        }
        prepared = [
            app.call(
                "control_prepare",
                {"session_id": session, "request_key": "prepare"},
                "alice",
            )
            for session in sessions.values()
        ]
        for operation in prepared:
            assert (
                wait_operation(app, operation["operation_id"])["state"] == "succeeded"
            )
        competing = app.call("control_open", {"robot_id": "one"}, "bob")["session_id"]
        assert (
            app.call(
                "control_prepare",
                {"session_id": competing, "request_key": "prepare"},
                "bob",
            )["error"]["code"]
            == "busy"
        )
        motion = app.call(
            "robot_move_joints",
            dict(
                session_id=sessions["one"],
                request_key="move",
                group="arm",
                targets={"shoulder": 0.3, "elbow": 0},
            ),
            "alice",
        )
        assert "error" not in app.call(
            "robot_observe", {"session_id": sessions["two"]}, "alice"
        )
        assert app.call("robot_stop", {"session_id": sessions["two"]}, "alice")[
            "stop_confirmed"
        ]
        assert wait_operation(app, motion["operation_id"])["state"] == "succeeded"


def test_restart_retry_finds_durable_admission_without_live_session(tmp_path):
    from lia_workbench.agent.admission import AdmissionStore

    store = AdmissionStore(tmp_path / "control.sqlite")
    original, _ = store.accept(
        "alice", "lost-session", "control_prepare", "lost-key", {}
    )
    store.close()
    config = AgentConfig(
        root=tmp_path, endpoint="unix:///absent", robots={"mock": RobotConfig()}
    )
    with create_application(config) as app:
        result = app.call(
            "control_prepare",
            dict(session_id="lost-session", request_key="lost-key"),
            "alice",
        )
        assert result["operation_id"] == original["operation_id"]
        assert result["state"] == "unknown" and result["submitted"] is None


def test_shared_call_record_is_never_exposed_to_authenticated_principals(tmp_path):
    from lia_workbench.record import read_records

    config = AgentConfig(
        root=tmp_path,
        endpoint="unix:///absent",
        robots={"mock": RobotConfig()},
        token_files={"alice": "unused", "bob": "unused"},
    )
    with create_application(config) as app:
        app.reject(
            "bad",
            {
                "nested": {"access_token": "never-record-me"},
                "text": "Bearer also-private",
            },
            "alice",
            "bad",
        )
        app.call("control_open", {"robot_id": "mock"}, "bob")
        assert (
            app.artifacts("alice")
            == app.artifacts("bob")
            == app.artifacts("local")
            == []
        )
        events = app.call("recording_events", {}, "alice")["events"]
        assert all(event["principal"] == "alice" for event in events)
        assert events[0]["arguments"]["nested"]["access_token"] == "[redacted]"
        path = app._recording.run.path
    saved = str([record.data for record in read_records(path)])
    assert "never-record-me" not in saved and "also-private" not in saved


def test_killed_control_process_reports_unknown_and_releases_robot_reservation(
    tmp_path, monkeypatch
):
    from lia_robots.daemon.client import DaemonClient

    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    endpoint = "unix://" + str(tmp_path / "daemon.sock")
    config = AgentConfig(
        root=tmp_path / "records", endpoint=endpoint, robots={"mock": RobotConfig()}
    )
    with (
        RobotDaemon({"mock": RobotInstance("lia_mock")}, endpoint=endpoint),
        create_application(config) as app,
    ):
        session = app.call("control_open", {"robot_id": "mock"}, "alice")["session_id"]
        wait_operation(
            app,
            app.call(
                "control_prepare",
                {"session_id": session, "request_key": "prepare"},
                "alice",
            )["operation_id"],
        )
        operation = app.call(
            "robot_move_joints",
            dict(
                session_id=session,
                request_key="motion",
                group="arm",
                targets={"shoulder": 0.8, "elbow": 0},
            ),
            "alice",
        )
        deadline = time.monotonic() + 5
        while (
            app.call(
                "operation_status", {"operation_id": operation["operation_id"]}, "alice"
            ).get("submitted")
            is not True
        ):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        app._sessions[session].process._process.kill()
        result = wait_operation(app, operation["operation_id"])
        assert (
            result["state"] == "unknown"
            and result["submitted"] is True
            and result["stop_confirmed"] is None
        )
        deadline = time.monotonic() + 5
        while (
            app._robot_slots
            or DaemonClient(endpoint).request("robot.list")[0]["controller"]
        ):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        replacement = app.call("control_open", {"robot_id": "mock"}, "alice")[
            "session_id"
        ]
        prepared = app.call(
            "control_prepare",
            {"session_id": replacement, "request_key": "fresh"},
            "alice",
        )
        assert wait_operation(app, prepared["operation_id"])["state"] == "succeeded"


def test_record_consumer_failure_stops_control_but_keeps_diagnostics_available(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    endpoint = "unix://" + str(tmp_path / "daemon.sock")
    config = AgentConfig(
        root=tmp_path / "records", endpoint=endpoint, robots={"mock": RobotConfig()}
    )
    with (
        RobotDaemon({"mock": RobotInstance("lia_mock")}, endpoint=endpoint),
        create_application(config) as app,
    ):
        session = app.call("control_open", {"robot_id": "mock"}, "alice")["session_id"]
        operation = app.call(
            "control_prepare",
            {"session_id": session, "request_key": "prepare"},
            "alice",
        )
        assert wait_operation(app, operation["operation_id"])["state"] == "succeeded"
        consumer = app._recording.run._recorder._process
        consumer.kill()
        consumer.wait(2)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = app.call("control_status", {"session_id": session}, "alice")
            if status["phase"] == "closed":
                break
            time.sleep(0.05)
        assert (
            status["phase"] == "closed"
            and status["stop_confirmed"]
            and status["released"]
        )
        assert app.call("recording_status", {}, "alice")["state"] == "failed"


def test_delayed_cancel_of_completed_operation_does_not_stop_its_successor(
    tmp_path, monkeypatch
):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    endpoint = "unix://" + str(tmp_path / "daemon.sock")
    config = AgentConfig(
        root=tmp_path / "records", endpoint=endpoint, robots={"mock": RobotConfig()}
    )
    with (
        RobotDaemon({"mock": RobotInstance("lia_mock")}, endpoint=endpoint),
        create_application(config) as app,
        ThreadPoolExecutor() as pool,
    ):
        session = app.call("control_open", {"robot_id": "mock"}, "alice")["session_id"]
        wait_operation(
            app,
            app.call(
                "control_prepare",
                {"session_id": session, "request_key": "prepare"},
                "alice",
            )["operation_id"],
        )
        first = app.call(
            "robot_move_joints",
            dict(
                session_id=session,
                request_key="a",
                group="arm",
                targets={"shoulder": 0.04, "elbow": 0},
            ),
            "alice",
        )
        entered, release = threading.Event(), threading.Event()
        stop = app._stop

        def delayed(session, expected_operation=None):
            if expected_operation == first["operation_id"]:
                entered.set()
                assert release.wait(8)
            return stop(session, expected_operation)

        monkeypatch.setattr(app, "_stop", delayed)
        cancelled = pool.submit(
            app.call,
            "operation_cancel",
            {"operation_id": first["operation_id"]},
            "alice",
        )
        try:
            assert entered.wait(3)
            assert wait_operation(app, first["operation_id"])["state"] == "succeeded"
            second = app.call(
                "robot_move_joints",
                dict(
                    session_id=session,
                    request_key="b",
                    group="arm",
                    targets={"shoulder": 0.8, "elbow": 0},
                ),
                "alice",
            )
        finally:
            release.set()
        assert cancelled.result()["error"]["code"] == "conflict"
        assert app.call(
            "operation_status", {"operation_id": second["operation_id"]}, "alice"
        )["state"] in ("accepted", "running")
        app.call("robot_stop", {"session_id": session}, "alice")

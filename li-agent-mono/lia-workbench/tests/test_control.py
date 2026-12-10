import time

from lia_robots.daemon.config import RobotInstance
from lia_robots.daemon.supervisor import RobotDaemon
from lia_workbench.agent.config import AgentConfig, RobotConfig
from lia_workbench.agent.control import ControlProcess


def resource_adapter(config, robot_id, **kwargs):
    from dataclasses import replace
    from io import BytesIO
    from zipfile import ZipFile
    from lia_robots.robots.mock import MockEmbodiment
    from lia_workbench.agent.robots import RobotAdapter

    body = MockEmbodiment()
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("resource", b"x" * (9 * 1024**2))
    body.model = replace(body.model, resources=data.getvalue())
    return RobotAdapter(body, config.robots[robot_id], **kwargs)


def test_prepare_stages_resources_before_submitting_bounded_event(tmp_path):
    from pathlib import Path
    from lia_workbench import read_records

    config = AgentConfig(
        root=tmp_path, endpoint="unix:///absent", robots={"mock": RobotConfig()}
    )
    with ControlProcess(
        config, "mock", "resources", adapter_factory=resource_adapter
    ) as process:
        process.request("prepare", {}, timeout_s=10)
    (path,) = tmp_path.glob("run-*/records.rrd")
    model = next(
        r.data["model"]
        for r in read_records(path)
        if r.data.get("event") == "robot.prepared"
    )
    assert "resources" not in model
    assert Path(model["resource_bundle"]).stat().st_size > 8 * 1024**2


def test_remote_control_process_releases_on_lease_expiry(tmp_path, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    endpoint = "unix://" + str(tmp_path / "daemon.sock")
    with RobotDaemon({"mock": RobotInstance("lia_mock")}, endpoint=endpoint):
        config = AgentConfig(
            root=tmp_path / "records",
            endpoint=endpoint,
            robots={"mock": RobotConfig()},
            lease_s=2,
            rpc_timeout_s=1,
        )
        with ControlProcess(config, "mock", "control-1") as process:
            assert process.request("prepare", {}, timeout_s=10)["positions"] == {
                "shoulder": 0.0,
                "elbow": 0.0,
            }
            deadline = time.monotonic() + 6
            while process.status()["phase"] != "closed" and time.monotonic() < deadline:
                time.sleep(0.05)
            status = process.status()
            assert status["phase"] == "closed"
            assert status["stop_confirmed"] is True


def test_stop_does_not_prepare_an_open_control_process(tmp_path, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    endpoint = "unix://" + str(tmp_path / "daemon.sock")
    with RobotDaemon({"mock": RobotInstance("lia_mock")}, endpoint=endpoint):
        config = AgentConfig(
            root=tmp_path / "records", endpoint=endpoint, robots={"mock": RobotConfig()}
        )
        with ControlProcess(config, "mock", "unprepared") as process:
            stopped = process.request("stop", {})
            assert stopped["phase"] == "open"
            assert stopped["prepared"] is False


def unconfirmed_adapter(config, robot_id, **kwargs):
    from lia_robots.robots.mock import MockEmbodiment
    from lia_workbench.agent.robots import RobotAdapter

    class Unconfirmed(RobotAdapter):
        def execute(self, plan_id, cancelled, feedback):
            feedback(
                {
                    "submitted": True,
                    "sequence_complete": False,
                    "feedback_reached": False,
                }
            )
            raise RuntimeError("injected motion failure")

        def stop(self):
            return {"stop_confirmed": False}

    return Unconfirmed(MockEmbodiment(), config.robots[robot_id], **kwargs)


def test_motion_failure_with_unconfirmed_stop_refuses_next_motion(tmp_path):
    import pytest

    config = AgentConfig(
        root=tmp_path, endpoint="unix:///absent", robots={"mock": RobotConfig()}
    )
    with ControlProcess(
        config, "mock", "fault", adapter_factory=unconfirmed_adapter
    ) as process:
        process.request("prepare", {}, timeout_s=10)
        args = {
            "group": "arm",
            "targets": {"shoulder": 0.1, "elbow": 0},
            "operation_id": "motion",
        }
        with pytest.raises(RuntimeError, match="injected motion failure"):
            process.request("move", args)
        assert process.status()["phase"] == "faulted"
        assert process.status()["stop_confirmed"] is False
        with pytest.raises(RuntimeError, match="not ready"):
            process.request("move", args)


def mock_adapter(config, robot_id, **kwargs):
    from lia_robots.robots.mock import MockEmbodiment
    from lia_workbench.agent.robots import RobotAdapter

    class SlowObservation(RobotAdapter):
        def observe(self, cameras=None, **arguments):
            if cameras == ["slow"]:
                time.sleep(2)
                cameras = []
            return super().observe(cameras, **arguments)

    return SlowObservation(MockEmbodiment(), config.robots[robot_id], **kwargs)


def test_stop_bypasses_slow_observation_and_saturated_command_channel(tmp_path):
    import os
    import signal
    from concurrent.futures import ThreadPoolExecutor

    config = AgentConfig(
        root=tmp_path,
        endpoint="unix:///absent",
        robots={"mock": RobotConfig()},
        rpc_timeout_s=1,
    )
    with (
        ControlProcess(
            config, "mock", "saturated", adapter_factory=mock_adapter
        ) as process,
        ThreadPoolExecutor() as pool,
    ):
        process.request("prepare", {}, timeout_s=10)
        observation = pool.submit(
            process.request, "observe", {"cameras": ["slow"]}, timeout_s=5
        )
        time.sleep(0.1)
        started = time.monotonic()
        assert process.request("stop", {}, timeout_s=2)["stop_confirmed"]
        assert time.monotonic() - started < 1.5
        assert not observation.done()
        observation.result()
        os.kill(process._process.pid, signal.SIGSTOP)
        try:
            for _ in range(10000):
                try:
                    process.renew()
                except BlockingIOError:
                    break
            else:
                raise AssertionError("command channel never saturated")
            stopped = pool.submit(process.request, "stop", {}, timeout_s=3)
            time.sleep(0.05)
        finally:
            os.kill(process._process.pid, signal.SIGCONT)
        assert stopped.result()["stop_confirmed"]


def test_parent_channel_loss_closes_independent_control_process(tmp_path):
    config = AgentConfig(
        root=tmp_path,
        endpoint="unix:///absent",
        robots={"mock": RobotConfig()},
        rpc_timeout_s=1,
    )
    with ControlProcess(
        config, "mock", "lost-parent", adapter_factory=mock_adapter
    ) as process:
        process.request("prepare", {}, timeout_s=10)
        process._commands.close()
        process._safety.close()
        deadline = time.monotonic() + 5
        while process.status()["phase"] != "closed" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert process.status()["phase"] == "closed"
        assert process.status()["released"] and process.status()["stop_confirmed"]

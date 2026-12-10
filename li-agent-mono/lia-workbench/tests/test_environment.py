import json
import socket

import pytest

from lia_workbench.agent.config import AgentConfig, RobotConfig
from lia_workbench.agent.environment import RobotEnvironment
from lia_robots.daemon.client import DaemonClient


def configuration(tmp_path):
    daemon = tmp_path / "robotd.yaml"
    daemon.write_text("robots:\n  mock:\n    robot_type: lia_mock\n")
    return AgentConfig(
        root=tmp_path / "records",
        endpoint="unix://" + str(tmp_path / "robotd.sock"),
        robots={"mock": RobotConfig()},
        robotd_config=daemon,
        port=0,
        startup_timeout_s=10,
    )


def test_composition_owns_mock_and_startup_does_not_acquire_control(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    config = configuration(tmp_path)
    with RobotEnvironment(config, compose=True) as environment:
        assert environment.url.endswith("/mcp")
        client = DaemonClient(config.endpoint, timeout_s=1)
        robots = client.request("robot.list")
        assert robots[0]["state"] == "running"
        assert not robots[0]["controller"]
    with pytest.raises((OSError, ConnectionError)):
        DaemonClient(config.endpoint, timeout_s=0.2).request("robot.list")


def test_bind_failure_rolls_back_owned_daemon(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    config = replace(configuration(tmp_path), port=sock.getsockname()[1])
    try:
        with pytest.raises(OSError):
            RobotEnvironment(config, compose=True).start()
        with pytest.raises((OSError, ConnectionError)):
            DaemonClient(config.endpoint, timeout_s=0.2).request("robot.list")
    finally:
        sock.close()


def test_http_restarts_after_closing_connections_without_sharing_listener(tmp_path):
    from dataclasses import replace

    with RobotEnvironment(configuration(tmp_path)) as environment:
        config = replace(environment.config, port=environment._socket.getsockname()[1])
        with pytest.raises(OSError):
            RobotEnvironment(config).start()
        with socket.create_connection((config.host, config.port), timeout=5) as client:
            client.sendall(
                (
                    "GET /api/monitor/snapshot HTTP/1.1\r\n"
                    f"Host: {config.host}:{config.port}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode()
            )
            response = bytearray()
            while chunk := client.recv(65536):
                response.extend(chunk)
            assert response.startswith(b"HTTP/1.1 200")

    with RobotEnvironment(config) as restarted:
        assert restarted.url == environment.url


def test_composition_rejects_existing_endpoint_and_preserves_existing_daemon(
    tmp_path, monkeypatch
):
    from lia_robots.daemon.config import RobotInstance
    from lia_robots.daemon.supervisor import RobotDaemon

    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    config = configuration(tmp_path)
    with RobotDaemon({"mock": RobotInstance("lia_mock")}, endpoint=config.endpoint):
        original = DaemonClient(config.endpoint).request("daemon.status")["pid"]
        with pytest.raises(RuntimeError):
            RobotEnvironment(config, compose=True).start()
        assert DaemonClient(config.endpoint).request("daemon.status")["pid"] == original


@pytest.mark.parametrize("termination", ["SIGINT", "SIGTERM", "SIGKILL"])
def test_composition_process_loss_cleans_owned_daemon(
    tmp_path, monkeypatch, termination
):
    import os
    import signal
    import subprocess
    import sys
    import time

    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    config = configuration(tmp_path)
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps(
            dict(
                root=str(config.root),
                endpoint=config.endpoint,
                robots={"mock": {}},
                robotd_config=str(config.robotd_config),
                port=0,
                shutdown_timeout_s=2,
            )
        )
    )
    with (tmp_path / "service.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "lia_workbench.cli", "up", "--config", str(path)],
            stdout=log,
            stderr=log,
        )
        try:
            deadline = time.monotonic() + 15
            while True:
                assert process.poll() is None
                if '"mcp_connected": true' in (tmp_path / "service.log").read_text():
                    break
                assert time.monotonic() < deadline
                time.sleep(0.05)
            daemon_pid = DaemonClient(config.endpoint).request("daemon.status")["pid"]
            os.kill(process.pid, getattr(signal, termination))
            process.wait(10)
            deadline = time.monotonic() + 10
            while True:
                try:
                    DaemonClient(config.endpoint, timeout_s=0.2).request(
                        "daemon.status"
                    )
                except (OSError, ConnectionError):
                    break
                assert time.monotonic() < deadline, (
                    f"owned daemon {daemon_pid} survived"
                )
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(10)


@pytest.mark.parametrize("failure", ["timeout", "worker"])
def test_startup_failure_rolls_back_owned_resources(tmp_path, monkeypatch, failure):
    from dataclasses import replace

    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    config = configuration(tmp_path)
    if failure == "timeout":
        config = replace(config, startup_timeout_s=0.01)
    else:
        config.robotd_config.write_text(
            "robots:\n  mock:\n    robot_type: lia_mock\n    overrides:\n      control_hz: 0\n"
        )
    environment = RobotEnvironment(config, compose=True)
    with pytest.raises((TimeoutError, RuntimeError)):
        environment.start()
    assert all(item["device_stop_proven"] is False for item in environment.cleanup)
    if failure == "worker":
        assert any(item.get("error") for item in environment.cleanup)
    else:
        assert all(item["cleaned"] for item in environment.cleanup)
    with pytest.raises((OSError, ConnectionError)):
        DaemonClient(config.endpoint, timeout_s=0.2).request("daemon.status")


def test_connection_mode_releases_its_control_but_preserves_existing_daemon(
    tmp_path, monkeypatch
):
    import time
    from lia_robots.daemon.config import RobotInstance
    from lia_robots.daemon.supervisor import RobotDaemon

    monkeypatch.setenv("LIA_HOME", str(tmp_path / "home"))
    config = configuration(tmp_path)
    with RobotDaemon({"mock": RobotInstance("lia_mock")}, endpoint=config.endpoint):
        with RobotEnvironment(config) as environment:
            application = environment.application
            session = application.call("control_open", {"robot_id": "mock"})[
                "session_id"
            ]
            operation = application.call(
                "control_prepare", {"session_id": session, "request_key": "prepare"}
            )
            deadline = time.monotonic() + 10
            while (
                application.call(
                    "operation_status", {"operation_id": operation["operation_id"]}
                )["state"]
                != "succeeded"
            ):
                assert time.monotonic() < deadline
                time.sleep(0.05)
        robot = DaemonClient(config.endpoint).request("robot.list")[0]
        assert robot["state"] == "running" and not robot["controller"]

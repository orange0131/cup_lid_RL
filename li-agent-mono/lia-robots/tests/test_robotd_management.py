import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("msgpack")
pytest.importorskip("websockets.sync.server")
from inspect_robots.scene import Scene

from lia_robots.daemon import DaemonClient, RobotDaemon, RobotInstance
from lia_robots.daemon.config import load_instances
from lia_robots.daemon.logs import RuntimeLogs
from lia_robots.robots.remote import connect


def test_dynamic_lifecycle_and_history(tmp_path):
    with RobotDaemon({}, endpoint=f"unix://{tmp_path}/d.sock") as daemon:
        assert daemon.status() == {}
        daemon.start_robots(
            {"a": RobotInstance("lia_mock"), "b": RobotInstance("lia_mock")}
        )
        with connect(daemon.endpoint, robot_id="a") as client:
            client.reset(Scene("s", "hold"))
            daemon.stop_robot("a")
        assert daemon.status()["a"]["state"] == "stopped"
        assert daemon.status()["b"]["running"]
        daemon.stop_robot("a")
        daemon.start_robots({"a": RobotInstance("lia_mock")})
        assert daemon.status()["a"]["running"]
        with pytest.raises(ValueError, match="already"):
            daemon.start_robots({"a": RobotInstance("lia_mock")})
        with pytest.raises(KeyError):
            daemon.stop_robot("missing")


def test_invalid_batch_does_not_start_or_replace_workers(tmp_path):
    with RobotDaemon(
        {"old": RobotInstance("lia_mock")}, endpoint=f"unix://{tmp_path}/d.sock"
    ) as daemon:
        old_pid = daemon.status()["old"]["pid"]
        with pytest.raises(ValueError):
            daemon.start_robots(
                {
                    "new": RobotInstance("lia_mock"),
                    "bad": RobotInstance("franka_wuji", overrides={"robot_id": ""}),
                }
            )
        assert set(daemon.status()) == {"old"}
        assert daemon.status()["old"]["pid"] == old_pid


def test_batch_runtime_failure_rolls_back_only_new_workers(tmp_path):
    with RobotDaemon(
        {"old": RobotInstance("lia_mock")}, endpoint=f"unix://{tmp_path}/d.sock"
    ) as daemon:
        with pytest.raises(RuntimeError):
            daemon.start_robots(
                {
                    "new": RobotInstance("lia_mock"),
                    "bad": RobotInstance(
                        "franka_wuji",
                        overrides={
                            "robot_id": "bad",
                            "calibration_file": str(tmp_path / "absent.yaml"),
                        },
                    ),
                }
            )
        assert daemon.status()["old"]["running"]
        assert not daemon.status()["new"]["running"]
        assert daemon.status()["bad"]["state"] == "failed"


def cli(endpoint, *arguments):
    return subprocess.run(
        [sys.executable, "-m", "lia_robots.daemon", "-e", endpoint, *arguments],
        capture_output=True,
        text=True,
        timeout=20,
    )


@pytest.mark.parametrize("transport", ["unix", "ws"])
def test_cli_commands_and_authoritative_sessions(transport, tmp_path):
    endpoint = (
        f"unix://{tmp_path}/d.sock" if transport == "unix" else "ws://127.0.0.1:0"
    )
    config = tmp_path / "robots.yaml"
    config.write_text(
        "robots:\n  a:\n    robot_type: lia_mock\n  b:\n    robot_type: lia_mock\n"
    )
    with RobotDaemon({}, endpoint=endpoint) as daemon:
        endpoint = daemon.endpoint
        assert json.loads(cli(endpoint, "-o", "json", "robot", "list").stdout) == []
        result = cli(endpoint, "robot", "start", "-c", str(config))
        assert result.returncode == 0, result.stderr
        with (
            connect(endpoint, robot_id="a") as controller,
            connect(endpoint, robot_id="a") as observer,
        ):
            assert json.loads(cli(endpoint, "-o", "json", "route", "list").stdout) == []
            controller.reset(Scene("s", "hold"))
            clients = json.loads(
                cli(endpoint, "-o", "json", "client", "list", "--robot", "a").stdout
            )
            assert len(clients) == 2
            assert sum(c["has_control"] for c in clients) == 1
            owner = next(c for c in clients if c["has_control"])
            routes = json.loads(cli(endpoint, "-o", "json", "route", "list").stdout)
            assert routes == [{"client_session": owner["session_id"], "robot_id": "a"}]
            detail = json.loads(
                cli(endpoint, "-o", "json", "robot", "status", "a").stdout
            )
            assert detail["controller"] == owner["session_id"]
            assert detail["device_state"] == "unknown"
            assert cli(endpoint, "robot", "list").stdout.startswith("ROBOT_ID")
            assert cli(endpoint, "robot", "logs", "a", "--tail", "1").returncode == 0
            observer.close()
            assert (
                json.loads(cli(endpoint, "-o", "json", "route", "list").stdout)
                == routes
            )
        assert json.loads(cli(endpoint, "-o", "json", "route", "list").stdout) == []
        assert cli(endpoint, "robot", "stop", "a").returncode == 0
        assert cli(endpoint, "robot", "stop", "a").returncode == 0
        assert cli(endpoint, "robot", "status", "missing").returncode == 1
        assert cli(endpoint, "client", "list", "--robot", "missing").returncode == 1
        assert cli(endpoint, "robot", "logs", "a", "--tail", "-1").returncode == 2
        assert cli(endpoint, "daemon", "logs").stdout
        assert cli(endpoint, "-V").returncode == 0
        assert cli(endpoint, "robot", "start", "--help").returncode == 0
        state = json.loads(cli(endpoint, "-o", "json", "daemon", "status").stdout)
        assert state["running_robots"] == 1
        assert state["clients"] == 0


def test_log_follow_interrupt_does_not_stop_daemon(tmp_path):
    with RobotDaemon(
        {"a": RobotInstance("lia_mock")}, endpoint=f"unix://{tmp_path}/d.sock"
    ) as daemon:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "lia_robots.daemon",
                "-e",
                daemon.endpoint,
                "robot",
                "logs",
                "a",
                "--follow",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            import select

            assert select.select([process.stdout], [], [], 10)[0]
            assert process.stdout.readline()
            process.send_signal(signal.SIGINT)
            assert process.wait(5) == 0
            assert daemon.status()["a"]["running"]
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(5)


def test_resolved_config_survives_deleted_client_files(tmp_path):
    instance = tmp_path / "robot.yaml"
    instance.write_text("robot_type: franka_wuji\nrobot_id: lab\n")
    config = tmp_path / "robotd.yaml"
    config.write_text("robots:\n  hosted_lab:\n    config: robot.yaml\n")
    instances = load_instances(config)
    instance.unlink()
    config.unlink()
    with RobotDaemon({}, endpoint=f"unix://{tmp_path}/d.sock") as daemon:
        client = DaemonClient(daemon.endpoint)
        client.request(
            "robot.start",
            robots={name: value.payload() for name, value in instances.items()},
        )
        assert (
            client.request("robot.status", robot_id="hosted_lab")["state"] == "running"
        )
        with connect(daemon.endpoint, robot_id="hosted_lab") as body:
            assert body.info.environment_id == "lab"
        client.request("robot.stop", robot_id="hosted_lab")
        assert (
            client.request("robot.status", robot_id="hosted_lab")["state"] == "stopped"
        )


@pytest.mark.parametrize("calibration_id", ["lab", "hosted_lab"])
def test_hosted_name_does_not_change_calibration_identity(tmp_path, calibration_id):
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text(
        f"robot_type: franka_wuji\nrobot_id: {calibration_id}\ntransforms: []\n"
    )
    instance = RobotInstance(
        "franka_wuji",
        overrides={"robot_id": "lab", "calibration_file": str(calibration)},
    )
    with RobotDaemon({}, endpoint=f"unix://{tmp_path}/d.sock") as daemon:
        if calibration_id != "lab":
            with pytest.raises(RuntimeError, match="not franka_wuji/lab"):
                daemon.start_robots({"hosted_lab": instance})
            assert daemon.status()["hosted_lab"]["state"] == "failed"
        else:
            daemon.start_robots({"hosted_lab": instance})
            with connect(daemon.endpoint, robot_id="hosted_lab") as body:
                assert body.info.environment_id == "lab"


def test_concurrent_starts_have_one_winner(tmp_path):
    with (
        RobotDaemon({}, endpoint=f"unix://{tmp_path}/d.sock") as daemon,
        ThreadPoolExecutor(2) as pool,
    ):

        def start():
            try:
                DaemonClient(daemon.endpoint).request(
                    "robot.start", robots={"a": RobotInstance("lia_mock").payload()}
                )
                return "started"
            except ValueError:
                return "duplicate"

        assert sorted(pool.map(lambda _: start(), range(2))) == ["duplicate", "started"]
        assert len(daemon.status()) == 1


def test_authentication_logs_and_json_redaction(tmp_path):
    secret = "test-bearer-value"
    token_file = tmp_path / "token"
    token_file.write_text(secret)
    with RobotDaemon(
        {secret: RobotInstance("lia_mock")}, endpoint="ws://127.0.0.1:0", token=secret
    ) as daemon:
        denied = cli(daemon.endpoint, "robot", "list")
        assert denied.returncode == 1 and not denied.stdout
        result = cli(daemon.endpoint, "--token-file", str(token_file), "daemon", "logs")
        assert result.returncode == 0, result.stderr
        assert secret not in result.stdout
        assert "[redacted]" in result.stdout
        assert (
            DaemonClient(daemon.endpoint, token=secret).request(
                "logs", robot_id=None, tail=0, cursor=None
            )["lines"]
            == []
        )


def test_logs_follow_new_records_and_full_table_output(tmp_path):
    name = "instance_" + "x" * 45
    with RobotDaemon(
        {name: RobotInstance("lia_mock")}, endpoint=f"unix://{tmp_path}/d.sock"
    ) as daemon:
        client = DaemonClient(daemon.endpoint)
        before = client.request("logs", robot_id=name, tail=0, cursor=None)
        with connect(daemon.endpoint, robot_id=name) as body:
            body.reset(Scene("s", "hold"))
            after = client.request(
                "logs", robot_id=name, tail=100, cursor=before["cursor"]
            )
            assert any("acquired control" in line for line in after["lines"])
        assert (
            len(client.request("logs", robot_id=name, tail=1, cursor=None)["lines"])
            == 1
        )
        assert name not in cli(daemon.endpoint, "robot", "list").stdout
        assert name in cli(daemon.endpoint, "--no-trunc", "robot", "list").stdout
        assert name in cli(daemon.endpoint, "-o", "json", "robot", "list").stdout


def test_failed_worker_stop_stays_failed(tmp_path):
    with RobotDaemon(
        {"a": RobotInstance("lia_mock")}, endpoint=f"unix://{tmp_path}/d.sock"
    ) as daemon:
        process = daemon._workers["a"].process
        process.kill()
        process.join(3)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="unconfirmed"):
                DaemonClient(daemon.endpoint).request("robot.stop", robot_id="a")
        assert daemon.status()["a"]["state"] == "failed"


def test_empty_daemon_cli_and_exit_codes(tmp_path):
    endpoint = f"unix://{tmp_path}/d.sock"
    process = subprocess.Popen(
        [sys.executable, "-m", "lia_robots.daemon", "-e", endpoint, "daemon", "run"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        import select

        assert select.select([process.stderr], [], [], 10)[0]
        assert "robotd ready" in process.stderr.readline()
        assert json.loads(cli(endpoint, "-o", "json", "robot", "list").stdout) == []
        assert cli(endpoint, "robot", "start").returncode == 2
        assert cli(endpoint, "daemon", "run", "--cert", "missing").returncode == 2
        assert cli(endpoint, "daemon", "run").returncode == 1
        assert cli(endpoint, "daemon", "status").returncode == 0
    finally:
        process.terminate()
        assert process.wait(10) == 0
    assert cli(endpoint, "daemon", "status").returncode == 1


def test_log_cursor_waits_for_complete_record_before_redacting(tmp_path):
    logs = RuntimeLogs(tmp_path, secret="test-bearer-value")
    path = Path(logs.robot_path("a"))
    path.write_bytes(b"complete\nlog test-bearer-")
    first = logs.read("a")
    assert first == {"lines": ["complete"], "cursor": len(b"complete\n")}
    assert logs.read("a", tail=0)["cursor"] == first["cursor"]
    with path.open("ab") as stream:
        stream.write(b"value\n")
    following = logs.read("a", cursor=first["cursor"])
    assert following["lines"] == ["log [redacted]"]

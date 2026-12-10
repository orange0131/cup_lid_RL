import os
from pathlib import Path
import json
import select
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

pytest.importorskip("msgpack")
pytest.importorskip("websockets.sync.server")
from inspect_robots.scene import Scene
from inspect_robots.types import Action

from lia_robots.robots.remote import connect
from lia_robots.daemon.config import load_instances
from lia_robots.daemon import RobotDaemon, RobotInstance, status


@pytest.mark.parametrize("transport", ["unix", "ws"])
def test_two_workers_are_isolated_and_connections_die_with_worker(transport, tmp_path):
    endpoint = (
        f"unix://{tmp_path}/robotd.sock" if transport == "unix" else "ws://127.0.0.1:0"
    )
    robots = {name: RobotInstance("lia_mock") for name in ("a", "b")}
    with RobotDaemon(robots, endpoint=endpoint) as daemon:
        states = status(daemon.endpoint)
        assert len({s["pid"] for s in states.values()} | {os.getpid()}) == 3
        assert all(s["running"] for s in states.values())
        with (
            connect(daemon.endpoint, robot_id="a") as first,
            connect(daemon.endpoint, robot_id="b") as second,
        ):
            first.reset(Scene("s", "hold"))
            second.reset(Scene("s", "hold"))
            first.step(Action(np.array([0.1, 0.2])))
            daemon._workers["a"].process.kill()
            daemon._workers["a"].process.join(2)
            with pytest.raises(Exception):
                first.step(Action(np.zeros(2)))
            assert second.step(Action(np.zeros(2))).observation.state_time > 0
            assert not status(daemon.endpoint)["a"]["running"]
    assert not any(worker.process.is_alive() for worker in daemon._workers.values())
    if transport == "unix":
        assert not (tmp_path / "robotd.sock").exists()


def test_config_selection_and_paths(tmp_path):
    instance = tmp_path / "robot.yaml"
    instance.write_text("robot_type: franka_wuji\nrobot_id: lab\n")
    config = tmp_path / "robotd.yaml"
    config.write_text(
        "robots:\n  hosted_lab:\n    config: robot.yaml\n  mock:\n    robot_type: lia_mock\n"
    )
    instances = load_instances(config, "hosted_lab")
    assert instances["hosted_lab"].config_file is None
    assert instances["hosted_lab"].overrides["robot_id"] == "lab"
    instance.unlink()
    assert (
        instances["hosted_lab"].resolved("renamed_lab").overrides["robot_id"] == "lab"
    )
    with pytest.raises(ValueError):
        load_instances(config, "missing")
    with pytest.raises(ValueError):
        load_instances(config, "hosted_lab,hosted_lab")


def test_config_rejects_mismatched_robot_type(tmp_path):
    (tmp_path / "robot.yaml").write_text("robot_type: franka_wuji\nrobot_id: lab\n")
    config = tmp_path / "robotd.yaml"
    config.write_text(
        "robots:\n  hosted_lab:\n    config: robot.yaml\n    robot_type: franka_sharpa\n"
    )
    with pytest.raises(ValueError, match="type"):
        load_instances(config)


def test_startup_failure_cleans_previously_started_workers(tmp_path):
    daemon = RobotDaemon(
        {
            "good": RobotInstance("lia_mock"),
            "bad": RobotInstance("franka_wuji", overrides={"robot_id": ""}),
        },
        endpoint=f"unix://{tmp_path}/daemon.sock",
    )
    with pytest.raises(ValueError, match="robot_id is required"):
        daemon.start()
    assert not any(worker.process.is_alive() for worker in daemon._workers.values())


@pytest.mark.parametrize("crash", [False, True])
def test_cli_group_interrupt_and_supervisor_crash_release_workers(tmp_path, crash):
    config = tmp_path / "robots.yaml"
    config.write_text("robots:\n  a:\n    robot_type: lia_mock\n")
    endpoint = f"unix://{tmp_path}/cli.sock"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lia_robots.daemon",
            "--endpoint",
            endpoint,
            "daemon",
            "run",
            "--config",
            str(config),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    pid = None
    try:
        assert select.select([process.stderr], [], [], 10)[0]
        assert "robotd ready" in process.stderr.readline()
        pid = status(endpoint)["a"]["pid"]
        with connect(endpoint, robot_id="a") as body:
            body.reset(Scene("s", "hold"))
        if crash:
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGINT)
        process.wait(10)
        if not crash:
            assert process.returncode == 0, process.stderr.read()
        deadline = time.monotonic() + 4
        while Path(f"/proc/{pid}/stat").exists():
            if Path(f"/proc/{pid}/stat").read_text().split()[2] == "Z":
                break
            assert time.monotonic() < deadline, "worker survived its supervisor"
            time.sleep(0.02)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(3)

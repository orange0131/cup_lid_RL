import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from lia_robots.daemon import DaemonClient, RobotDaemon, RobotInstance
from lia_robots.daemon.config import instances_from_payload, load_instances
from lia_robots.daemon.launch import ManagedProcess, LaunchSpec


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for process state"
        time.sleep(0.05)


def alive(pid):
    path = Path(f"/proc/{pid}/stat")
    return path.exists() and path.read_text().split()[2] != "Z"


@pytest.fixture
def launch(tmp_path):
    script = tmp_path / "device.py"
    script.write_text("""
import json, os, pathlib, signal, subprocess, sys, time
root = pathlib.Path(os.environ['LIA_LAUNCH_DIR'])
record = pathlib.Path(sys.argv[1])
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1000)'])
record.write_text(json.dumps(dict(pid=os.getpid(), child=child.pid,
    cwd=os.getcwd(), robot_id=os.environ['LIA_ROBOT_ID'],
    value=os.environ.get('DEVICE_VALUE'), directory=str(root))))
print('synthetic driver started', flush=True)
running = True
def stop(*_):
    global running
    running = False
signal.signal(signal.SIGTERM, stop)
time.sleep(.15)
(root / 'ready').touch()
while running:
    if (root / 'crash').exists():
        sys.exit(17)
    time.sleep(.03)
child.wait()
(root / 'stopped').touch()
""")
    return LaunchSpec(
        command=[sys.executable, str(script), str(tmp_path / "process.json")],
        cwd=str(tmp_path),
        env={"DEVICE_VALUE": "literal $HOME; spaces"},
        startup_probe=[
            sys.executable,
            "-c",
            "import os,pathlib,sys; sys.exit(not (pathlib.Path(os.environ['LIA_LAUNCH_DIR'])/'ready').exists())",
        ],
        startup_timeout_s=5,
        shutdown_timeout_s=1,
    )


def record(tmp_path):
    return json.loads((tmp_path / "process.json").read_text())


@pytest.mark.parametrize(
    "values",
    [
        {"command": "python driver.py"},
        {"command": []},
        {"command": [""]},
        {"command": ["python"], "startup_probe": "true"},
        {"command": ["python"], "startup_timeout_s": float("nan")},
        {"command": ["python"], "shutdown_timeout_s": 0},
        {"command": ["python"], "env": {"bad=key": "value"}},
        {"command": ["python"], "env": {"LIA_LAUNCH_DIR": "override"}},
    ],
)
def test_invalid_launch(values):
    with pytest.raises(ValueError):
        LaunchSpec(**values)


def test_registry_resolution_is_lazy_and_payload_is_self_contained(tmp_path):
    config = tmp_path / "robotd.yaml"
    config.write_text("""
launches:
  device:
    command: [python, device.py]
    cwd: ..
    env: {DEVICE: value}
  unused:
    command: [python, "${oc.env:LIA_TEST_UNSET_DRIVER_COMMAND}"]
robots:
  hosted:
    robot_type: lia_mock
    launch: device
  external:
    robot_type: lia_mock
  unconfigured:
    robot_type: lia_mock
    launch: unused
""")
    selected = load_instances(config, "hosted,external")
    payload = {name: instance.payload() for name, instance in selected.items()}
    config.unlink()
    restored = instances_from_payload(payload)
    assert restored["hosted"].launch.cwd == str(tmp_path.parent)
    assert restored["hosted"].launch.command == ("python", "device.py")
    assert restored["external"].launch is None


def test_unknown_launch_rejected(tmp_path):
    config = tmp_path / "robotd.yaml"
    config.write_text(
        "robots:\n  mock:\n    robot_type: lia_mock\n    launch: absent\n"
    )
    with pytest.raises(ValueError, match="unknown launch"):
        load_instances(config)


def test_command_environment_readiness_logs_and_group_cleanup(tmp_path, launch):
    session = ManagedProcess(launch, robot_id="device", log_path=tmp_path / "robot.log")
    try:
        session.start()
        value = record(tmp_path)
        directory = Path(value["directory"])
        assert directory.joinpath("ready").exists()
        assert value["cwd"] == str(tmp_path)
        assert value["robot_id"] == "device"
        assert value["value"] == "literal $HOME; spaces"
        assert alive(value["pid"]) and alive(value["child"])
        assert session.poll() is None
        with pytest.raises(RuntimeError, match="only once"):
            session.start()
    finally:
        session.close()
    assert not alive(value["pid"]) and not alive(value["child"])
    assert directory.joinpath("stopped").exists()
    assert "synthetic driver started" in (tmp_path / "robot.log").read_text()
    session.close()


@pytest.mark.parametrize(
    "ready",
    [
        [sys.executable, "-c", "raise SystemExit(1)"],
        [sys.executable, "-c", "import time; time.sleep(1000)"],
    ],
)
def test_readiness_timeout_cleans_command_and_probe(tmp_path, launch, ready):
    spec = LaunchSpec(
        **{**launch.payload(), "startup_probe": ready, "startup_timeout_s": 0.5}
    )
    session = ManagedProcess(spec, robot_id="device", log_path=tmp_path / "robot.log")
    with pytest.raises(RuntimeError, match="readiness timed out"):
        session.start()
    value = record(tmp_path)
    assert not alive(value["pid"]) and not alive(value["child"])
    session.close()


def test_cancellation_during_readiness(tmp_path, launch):
    spec = LaunchSpec(
        **{
            **launch.payload(),
            "startup_probe": [sys.executable, "-c", "raise SystemExit(1)"],
        }
    )
    session = ManagedProcess(spec, robot_id="device", log_path=tmp_path / "robot.log")
    with pytest.raises(RuntimeError, match="cancelled"):
        session.start(cancelled=lambda: (tmp_path / "process.json").exists())
    value = record(tmp_path)
    assert not alive(value["pid"]) and not alive(value["child"])
    session.close()


def test_missing_executable_reports_startup_error(tmp_path):
    session = ManagedProcess(
        LaunchSpec(command=[str(tmp_path / "missing")]),
        robot_id="device",
        log_path=tmp_path / "robot.log",
    )
    with pytest.raises(RuntimeError, match="FileNotFoundError"):
        session.start()
    session.close()


@pytest.mark.parametrize("returncode", [0, 17])
def test_poll_reports_command_exit_code(tmp_path, launch, returncode):
    script = tmp_path / "device.py"
    script.write_text(
        script.read_text().replace("sys.exit(17)", f"sys.exit({returncode})")
    )
    session = ManagedProcess(launch, robot_id="device", log_path=tmp_path / "robot.log")
    session.start()
    try:
        value = record(tmp_path)
        Path(value["directory"], "crash").touch()
        wait_for(lambda: session.poll() is not None)
        assert session.poll() == returncode
    finally:
        with pytest.raises(RuntimeError, match="launch owner failed"):
            session.close()
    assert not alive(value["pid"]) and not alive(value["child"])


def test_forced_shutdown_reports_failure_without_leaking_process(tmp_path):
    script = (
        "import os,pathlib,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path(os.environ['LIA_LAUNCH_DIR'],'pid').write_text(str(os.getpid())); time.sleep(1000)"
    )
    spec = LaunchSpec(
        command=[sys.executable, "-c", script],
        startup_probe=["bash", "-c", 'test -f "$LIA_LAUNCH_DIR/pid"'],
        shutdown_timeout_s=0.1,
    )
    session = ManagedProcess(spec, robot_id="device", log_path=tmp_path / "robot.log")
    session.start()
    pid = int(Path(session._directory, "pid").read_text())
    with pytest.raises(RuntimeError, match="launch owner failed"):
        session.close()
    assert not alive(pid)


def test_guard_crash_is_detected_and_remaining_command_is_cleaned(tmp_path, launch):
    session = ManagedProcess(launch, robot_id="device", log_path=tmp_path / "robot.log")
    session.start()
    value = record(tmp_path)
    session._process.kill()
    session._process.join(3)
    with pytest.raises(RuntimeError, match="launch owner exited"):
        session.poll()
    with pytest.raises(RuntimeError, match="launch owner failed"):
        session.close()
    wait_for(lambda: not alive(value["pid"]) and not alive(value["child"]))


def test_daemon_start_stop_restart_and_dependency_failure(
    tmp_path, launch, monkeypatch
):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "lia"))
    with RobotDaemon(endpoint=f"unix://{tmp_path}/daemon.sock") as daemon:
        client = DaemonClient(daemon.endpoint, timeout_s=15)
        payload = RobotInstance("lia_mock", launch=launch).payload()
        config = tmp_path / "robotd.json"
        config.write_text(
            json.dumps(
                {
                    "launches": {"device": launch.payload()},
                    "robots": {
                        "device": {"robot_type": "lia_mock", "launch": "device"}
                    },
                }
            )
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "lia_robots.daemon",
                "-e",
                daemon.endpoint,
                "--timeout",
                "15",
                "robot",
                "start",
                "-c",
                str(config),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode == 0, result.stderr
        first = record(tmp_path)
        assert client.request("robot.status", robot_id="device")["state"] == "running"
        client.request("robot.stop", robot_id="device")
        assert not alive(first["pid"]) and not alive(first["child"])
        client.request("robot.start", robots={"device": payload})
        second = record(tmp_path)
        assert second["directory"] != first["directory"]
        Path(second["directory"], "crash").touch()
        wait_for(lambda: not daemon.status()["device"]["running"])
        assert daemon.status()["device"]["state"] == "failed"
        assert not alive(second["pid"]) and not alive(second["child"])
        assert any("exited unexpectedly (17)" in line for line in client.logs("device"))


def test_worker_crash_releases_launch_group(tmp_path, launch, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "lia"))
    with RobotDaemon(
        {"device": RobotInstance("lia_mock", launch=launch)},
        endpoint=f"unix://{tmp_path}/daemon.sock",
    ) as daemon:
        value = record(tmp_path)
        daemon._workers["device"].process.kill()
        daemon._workers["device"].process.join(3)
        wait_for(lambda: not alive(value["pid"]) and not alive(value["child"]))
        assert daemon.status()["device"]["state"] == "failed"


def test_batch_failure_cleans_new_launch_preserving_existing_worker(
    tmp_path, launch, monkeypatch
):
    monkeypatch.setenv("LIA_HOME", str(tmp_path / "lia"))
    bad = LaunchSpec(command=[sys.executable, "-c", "raise SystemExit(12)"])
    with RobotDaemon(
        {"existing": RobotInstance("lia_mock")},
        endpoint=f"unix://{tmp_path}/daemon.sock",
    ) as daemon:
        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            daemon.start_robots(
                {
                    "good": RobotInstance("lia_mock", launch=launch),
                    "bad": RobotInstance("lia_mock", launch=bad),
                }
            )
        assert daemon.status()["existing"]["state"] == "running"
        assert not daemon.status()["good"]["running"]
        value = record(tmp_path)
        assert not alive(value["pid"]) and not alive(value["child"])


@pytest.mark.parametrize("crash", [False, True])
def test_cli_shutdown_and_daemon_crash_release_launch(tmp_path, launch, crash):
    config = tmp_path / "robotd.json"
    config.write_text(
        json.dumps(
            {
                "launches": {"device": launch.payload()},
                "robots": {"device": {"robot_type": "lia_mock", "launch": "device"}},
            }
        )
    )
    endpoint = f"unix://{tmp_path}/cli.sock"
    with (tmp_path / "daemon.log").open("w") as stream:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "lia_robots.daemon",
                "-e",
                endpoint,
                "daemon",
                "run",
                "-c",
                str(config),
            ],
            env={**os.environ, "LIA_HOME": str(tmp_path / "lia")},
            stdout=stream,
            stderr=stream,
            start_new_session=True,
        )
    try:
        wait_for(lambda: "robotd ready" in (tmp_path / "daemon.log").read_text())
        value = record(tmp_path)
        if crash:
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGINT)
        process.wait(15)
        if not crash:
            assert process.returncode == 0, (tmp_path / "daemon.log").read_text()
        wait_for(lambda: not alive(value["pid"]) and not alive(value["child"]))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(3)


def test_cli_interrupt_during_long_readiness_cleans_launch(tmp_path, launch):
    spec = {
        **launch.payload(),
        "startup_probe": [sys.executable, "-c", "raise SystemExit(1)"],
        "startup_timeout_s": 300,
    }
    config = tmp_path / "robotd.json"
    config.write_text(
        json.dumps(
            {
                "launches": {"device": spec},
                "robots": {"device": {"robot_type": "lia_mock", "launch": "device"}},
            }
        )
    )
    with (tmp_path / "daemon.log").open("w") as stream:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "lia_robots.daemon",
                "-e",
                f"unix://{tmp_path}/cli.sock",
                "daemon",
                "run",
                "-c",
                str(config),
            ],
            stdout=stream,
            stderr=stream,
            env={**os.environ, "LIA_HOME": str(tmp_path / "lia")},
        )
    try:
        wait_for(lambda: (tmp_path / "process.json").exists())
        value = record(tmp_path)
        process.terminate()
        process.wait(10)
        assert (
            "shutdown requested during startup" in (tmp_path / "daemon.log").read_text()
        )
        wait_for(lambda: not alive(value["pid"]) and not alive(value["child"]))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(3)


def test_shipped_isaac_entries_use_gui_commands_and_fresh_ready_directory():
    config = Path(__file__).resolve().parents[2] / "data/robotd.yaml"
    instances = load_instances(
        config, "mock,isaac_fr3_mix,isaac_fr3_sharpa,isaac_fr3_wuji"
    )
    assert instances.pop("mock").launch is None
    for instance in instances.values():
        spec = instance.launch
        assert spec is not None
        command = " ".join(spec.command)
        assert "--headless" not in command
        assert "LIA_LAUNCH_DIR" in command
        assert "python -m lia_sim" in command
        assert f"data/robots/{instance.robot_type}.isaac.yaml" in command
        assert not any(
            task in command for task in ("sim-run", "sim-sharpa", "sim-wuji")
        )
        assert "LIA_LAUNCH_DIR" in " ".join(spec.startup_probe)
        assert Path(spec.cwd, "pixi.toml").is_file()

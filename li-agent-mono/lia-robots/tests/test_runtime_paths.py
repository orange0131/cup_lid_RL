import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from lia_robots.core.lock import DeviceLock


def test_lock_root_and_cross_process_exclusion(monkeypatch, tmp_path):
    home = tmp_path / "lia"
    monkeypatch.setenv("LIA_HOME", str(home))
    lock = DeviceLock()
    lock.acquire(["test-device"])
    filename = home / "locks" / (hashlib.sha256(b"test-device").hexdigest() + ".lock")
    probe = """
from lia_robots.core.lock import DeviceLock, DeviceLockedError
lock = DeviceLock()
try:
    lock.acquire(['test-device'])
except DeviceLockedError:
    raise SystemExit(3)
lock.release()
"""
    try:
        assert filename.exists()
        assert subprocess.run([sys.executable, "-c", probe]).returncode == 3
    finally:
        lock.release()
    assert filename.exists()
    assert subprocess.run([sys.executable, "-c", probe]).returncode == 0


def test_default_endpoint_and_override(monkeypatch):
    pytest.importorskip("websockets.sync.server")
    from lia_robots.daemon.__main__ import _parser

    monkeypatch.delenv("LIA_HOME", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/unused-xdg")
    assert (
        _parser().parse_args(["daemon", "status"]).endpoint
        == f"unix://{Path.home()}/.lia/run/robotd.sock"
    )
    monkeypatch.setenv("LIA_HOME", "~/custom-lia")
    assert (
        _parser().parse_args(["daemon", "status"]).endpoint
        == f"unix://{Path.home()}/custom-lia/run/robotd.sock"
    )
    assert (
        _parser().parse_args(["-e", "ws://localhost:8765", "daemon", "status"]).endpoint
        == "ws://localhost:8765"
    )


def test_worker_runtime_is_in_home(monkeypatch):
    pytest.importorskip("websockets.sync.server")
    from lia_robots.daemon import RobotDaemon, RobotInstance

    with tempfile.TemporaryDirectory(prefix="lia-home-") as directory:
        monkeypatch.setenv("LIA_HOME", directory)
        with RobotDaemon(
            {"a": RobotInstance("lia_mock")}, endpoint="ws://127.0.0.1:0"
        ) as daemon:
            runtime = Path(daemon._directory.name)
            assert runtime.parent == Path(directory) / "run"
            assert list(runtime.glob("*.sock"))
            assert list(runtime.glob("*.log"))
            assert runtime.stat().st_mode & 0o777 == 0o700
        assert not runtime.exists()


def test_cli_uses_home_without_endpoint(monkeypatch):
    pytest.importorskip("websockets.sync.server")
    from lia_robots.daemon import RobotDaemon

    with tempfile.TemporaryDirectory(prefix="lia-home-") as directory:
        monkeypatch.setenv("LIA_HOME", directory)
        endpoint = f"unix://{directory}/run/robotd.sock"
        with RobotDaemon({}, endpoint=endpoint):
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "lia_robots.daemon",
                    "-o",
                    "json",
                    "daemon",
                    "status",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert result.returncode == 0, result.stderr
            assert endpoint in result.stdout

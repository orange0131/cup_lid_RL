"""CPU reproductions of Kit's process-terminating shutdown behavior."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from lia_robodojo.client import WorkerClient
from lia_robodojo.configuration import RunConfig
from lia_robodojo.native import NativeBackend
from lia_robodojo.protocol import RemoteError


def test_monitor_is_stopped_before_kit_terminates_python():
    calls = []
    backend = NativeBackend.__new__(NativeBackend)
    backend.env = SimpleNamespace(close=lambda: calls.append("environment"))
    backend.monitor = SimpleNamespace(shutdown=lambda: calls.append("monitor"))

    def quit_python():
        calls.append("kit")
        raise SystemExit(0)

    backend.app = SimpleNamespace(close=quit_python)
    with pytest.raises(SystemExit):
        backend.close()
    assert calls == ["environment", "monitor", "kit"]


def test_cleanup_error_is_not_replaced_by_kit_exit_zero(monkeypatch):
    calls = []
    backend = NativeBackend.__new__(NativeBackend)

    def fail_environment():
        calls.append("environment")
        raise RuntimeError("native video writer cleanup failed")

    backend.env = SimpleNamespace(close=fail_environment)
    backend.monitor = SimpleNamespace(shutdown=lambda: calls.append("monitor"))
    backend.app = SimpleNamespace(close=lambda: calls.append("kit-exit-zero"))

    def process_exit(code):
        calls.append("exit")
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", process_exit)
    with pytest.raises(SystemExit) as error:
        backend.close()
    assert error.value.code != 0
    assert calls == ["environment", "monitor", "exit"]


def fast_exit_worker(tmp_path, *, startup_error=False):
    # The actual worker and socket protocol run in another process. This CPU
    # backend reproduces Kit close() calling _exit(), not robot physics.
    code = textwrap.dedent(f"""
        import os, sys, types
        from lia_robodojo.synthetic import SyntheticBackend
        class FastExitBackend(SyntheticBackend):
            def __init__(self, config, directory, *, defer_initialize=False):
                super().__init__(config, directory)
                if not defer_initialize:
                    try:
                        self.initialize()
                    except Exception:
                        self.close()
                        raise
            def initialize(self):
                if {startup_error!r}:
                    raise RuntimeError('stage initialized but environment creation failed')
            def close(self, *, exit_code=0):
                super().close()
                os._exit(exit_code)
        module = types.ModuleType('lia_robodojo.native')
        module.NativeBackend = FastExitBackend
        sys.modules[module.__name__] = module
        from lia_robodojo.worker import main
        main()
    """)
    config = RunConfig(worker_python=sys.executable, timeout_s=5)
    return WorkerClient(
        config,
        tmp_path / "native",
        tmp_path / "worker.log",
        command=[sys.executable, "-c", code],
    )


def test_close_ack_arrives_before_native_shutdown_exits_process(tmp_path):
    peer = fast_exit_worker(tmp_path)
    try:
        peer.call("describe")
        assert peer.call("close") == {"closed": True}
        assert peer.process.wait(timeout=5) == 0
    finally:
        peer.close()


def test_startup_error_arrives_before_native_shutdown(tmp_path):
    peer = fast_exit_worker(tmp_path, startup_error=True)
    try:
        with pytest.raises(
            RemoteError, match="stage initialized but environment creation failed"
        ):
            peer.call("describe")
        assert peer.process.wait(timeout=5) != 0
    finally:
        peer.close()


def test_renderer_probe_failure_is_not_hidden_by_fast_shutdown():
    probe = (
        Path(__file__).resolve().parents[3]
        / "lia-benchmarks/robodojo/lia_robodojo/diagnostics/runtime_probe.py"
    )
    code = textwrap.dedent("""
        import os, runpy, sys, types
        isaac = types.ModuleType('isaacsim')
        class FastExitApp:
            def __init__(self, config):
                pass
            def close(self, **kwargs):
                os._exit(0)
        isaac.SimulationApp = FastExitApp
        utils = types.ModuleType('isaacsim.core.utils.stage')
        def broken_stage():
            raise RuntimeError('renderer probe stage creation failed')
        utils.create_new_stage = broken_stage
        sys.modules[isaac.__name__] = isaac
        sys.modules[utils.__name__] = utils
        probe = sys.argv[1]
        sys.argv = [probe, '--defer-stage']
        runpy.run_path(probe, run_name='__main__')
    """)
    result = subprocess.run(
        [sys.executable, "-c", code, str(probe)],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode != 0
    assert "renderer probe stage creation failed" in result.stderr
    assert "ISAAC_APP_CAMERA_OK" not in result.stdout


def test_partial_kit_startup_error_preserves_nonzero_exit_without_app_reference(
    monkeypatch,
):
    # AppLauncher can construct Kit and then throw before assigning backend.app.
    # Its atexit handler still fast-exits zero unless the worker exits explicitly.
    backend = NativeBackend.__new__(NativeBackend)
    backend.env = backend.monitor = backend.app = None
    calls = []

    def process_exit(code):
        calls.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", process_exit)
    with pytest.raises(SystemExit) as error:
        backend.close(exit_code=1)
    assert error.value.code == 1
    assert calls == [1]

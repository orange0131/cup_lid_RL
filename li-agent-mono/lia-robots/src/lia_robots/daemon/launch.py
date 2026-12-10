"""Own a foreground command without knowing its application or device protocol."""

from dataclasses import asdict, dataclass, field
import math
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


@dataclass(frozen=True)
class LaunchSpec:
    command: tuple[str, ...]
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    startup_probe: tuple[str, ...] | None = None
    startup_timeout_s: float = 300.0
    shutdown_timeout_s: float = 10.0

    def __post_init__(self):
        for name in ("command", "startup_probe"):
            value = getattr(self, name)
            if value is None and name == "startup_probe":
                continue
            if (
                not isinstance(value, (list, tuple))
                or not value
                or any(not isinstance(arg, str) or "\0" in arg for arg in value)
                or not value[0]
            ):
                raise ValueError(f"launch {name} must be a non-empty argv list")
            object.__setattr__(self, name, tuple(value))
        if self.cwd is not None and (
            not isinstance(self.cwd, str) or not self.cwd or "\0" in self.cwd
        ):
            raise ValueError("launch cwd must be a path")
        if not isinstance(self.env, dict) or any(
            not isinstance(key, str)
            or not key
            or "=" in key
            or "\0" in key
            or not isinstance(value, str)
            or "\0" in value
            for key, value in self.env.items()
        ):
            raise ValueError(
                "launch env must map environment variable names to strings"
            )
        if set(self.env) & {"LIA_LAUNCH_DIR", "LIA_ROBOT_ID"}:
            raise ValueError("LIA_LAUNCH_DIR and LIA_ROBOT_ID are supplied by robotd")
        for name in ("startup_timeout_s", "shutdown_timeout_s"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"launch {name} must be finite and positive")

    def payload(self):
        values = asdict(self)
        values["command"] = list(self.command)
        values["startup_probe"] = (
            list(self.startup_probe) if self.startup_probe else None
        )
        return values


def _signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def _finish(process, timeout):
    if process is None:
        return False
    _signal_group(process.pid, signal.SIGTERM)
    forced = False
    try:
        process.wait(timeout)
    except subprocess.TimeoutExpired:
        forced = True
    finally:
        _signal_group(process.pid, signal.SIGKILL)
        process.wait()
    return forced


def _guard(spec, connection, directory, robot_id, log_path):
    # This separate owner also sees EOF if the embodiment worker is killed.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    process = probe = None
    with open(log_path, "a", buffering=1) as stream:
        env = {
            **os.environ,
            **spec.env,
            "LIA_LAUNCH_DIR": directory,
            "LIA_ROBOT_ID": robot_id,
        }
        options = dict(
            cwd=spec.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=stream,
            start_new_session=True,
        )
        try:
            process = subprocess.Popen(spec.command, **options)
            connection.send({"pid": process.pid})
            print(
                f"launch starting pid={process.pid} directory={directory}", file=stream
            )
            deadline = time.monotonic() + spec.startup_timeout_s
            ready = False
            while not stopping and not connection.poll(0.1):
                if process.poll() is not None:
                    connection.send({"returncode": process.returncode})
                    raise RuntimeError(
                        f"launch exited unexpectedly ({process.returncode})"
                    )
                if ready:
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError("launch readiness timed out")
                if spec.startup_probe:
                    if probe is None:
                        probe = subprocess.Popen(spec.startup_probe, **options)
                    if probe.poll() is None:
                        continue
                    code = probe.returncode
                    _finish(probe, 0)
                    probe = None
                    if code != 0:
                        continue
                connection.send({"ready": True})
                print("launch ready", file=stream)
                ready = True
        except BaseException as error:
            print(f"launch failed: {type(error).__name__}: {error}", file=stream)
            try:
                connection.send({"error": f"{type(error).__name__}: {error}"})
            except (BrokenPipeError, OSError):
                pass
            raise
        finally:
            try:
                _finish(probe, 0)
                if _finish(process, spec.shutdown_timeout_s):
                    raise RuntimeError("launch required forced shutdown")
                print("launch stopped", file=stream)
            finally:
                connection.close()


class ManagedProcess:
    def __init__(self, spec, *, robot_id, log_path):
        self.spec = spec
        self.robot_id, self.log_path = robot_id, log_path
        self._process = self._connection = None
        self._pid = None
        self._returncode = None
        self._started = False
        self._directory = tempfile.mkdtemp(prefix="launch-", dir=Path(log_path).parent)

    def start(self, cancelled=lambda: False):
        if self._started:
            raise RuntimeError("managed process may be started only once")
        self._started = True
        context = multiprocessing.get_context("spawn")
        self._connection, child = context.Pipe()
        process = context.Process(
            target=_guard,
            name=f"launch-{self.robot_id}",
            args=(self.spec, child, self._directory, self.robot_id, self.log_path),
        )
        try:
            try:
                process.start()
                self._process = process
            finally:
                child.close()
            self._wait_until_ready(cancelled)
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(str(cleanup_error))
            raise

    @property
    def pid(self):
        return self._pid

    def _wait_until_ready(self, cancelled):
        deadline = time.monotonic() + self.spec.startup_timeout_s + 5
        while True:
            if cancelled():
                raise RuntimeError("launch startup cancelled")
            if time.monotonic() >= deadline:
                raise TimeoutError("launch owner did not become ready")
            if self._connection.poll(0.1):
                event = self._event()
                if "pid" in event:
                    self._pid = event["pid"]
                if "returncode" in event:
                    raise RuntimeError(
                        f"launch exited unexpectedly ({event['returncode']})"
                    )
                if event.get("ready"):
                    return

    def _event(self):
        try:
            event = self._connection.recv()
        except EOFError:
            raise RuntimeError("launch owner exited") from None
        if "error" in event:
            raise RuntimeError(event["error"])
        return event

    def poll(self):
        if self._returncode is not None:
            return self._returncode
        if self._connection is None:
            raise RuntimeError("managed process is not running")
        while self._connection.poll():
            event = self._event()
            if "returncode" in event:
                self._returncode = event["returncode"]
                return self._returncode
        if not self._process.is_alive():
            raise RuntimeError("launch owner exited")
        return None

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        process, self._process = self._process, None
        if process is None:
            return
        process.join(self.spec.shutdown_timeout_s + 5)
        if process.is_alive():
            if self._pid is not None:
                _signal_group(self._pid, signal.SIGKILL)
            process.kill()
            process.join(3)
        if process.exitcode != 0:
            if self._pid is not None:
                _signal_group(self._pid, signal.SIGKILL)
            raise RuntimeError(
                f"launch owner failed ({process.exitcode}); see robot logs"
            )

"""Own one official runtime process and one exclusive local control session."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading

from .configuration import RunConfig
from .protocol import VERSION, ProtocolError, RemoteError, receive, send
from .runtime import worker_environment


def stop_process_group(process: subprocess.Popen):
    """Reap the runtime and kill monitors even when the process leader crashed."""

    def signal_group(value):
        try:
            os.killpg(process.pid, value)
        except ProcessLookupError:
            pass

    signal_group(signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        signal_group(signal.SIGKILL)
        process.wait(timeout=5)
    signal_group(signal.SIGKILL)


class WorkerClient:
    def __init__(
        self, config: RunConfig, native_dir: Path, log_path: Path, *, command=None
    ):
        self.config = config.resolved()
        self.native_dir, self.log_path = native_dir.resolve(), log_path.resolve()
        self.command = command
        self.process = None
        self.socket = None
        self._log = None
        self._id = 0
        self._closed = False
        self._lock = threading.Lock()

    def start(self):
        if self._closed:
            raise RuntimeError("worker client is closed")
        if self.process is not None:
            return
        env = worker_environment(synthetic=self.config.synthetic)
        env["LIA_ROBODOJO_CONFIG"] = json.dumps(
            {**self.config.__dict__, "native_dir": str(self.native_dir)}
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.native_dir.mkdir(parents=True, exist_ok=True)
        parent, child = socket.socketpair()
        self._log = self.log_path.open("wb")
        env["LIA_ROBODOJO_FD"] = str(child.fileno())
        argv = self.command or [self.config.worker_python, "-m", "lia_robodojo.worker"]
        try:
            self.process = subprocess.Popen(
                argv,
                env=env,
                pass_fds=(child.fileno(),),
                stdout=self._log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.socket = parent
        except BaseException:
            parent.close()
            self._log.close()
            raise
        finally:
            child.close()

    def call(self, op: str, *, startup=False, **args):
        with self._lock:
            self.start()
            self._id += 1
            timeout = (
                self.config.startup_timeout_s if startup else self.config.timeout_s
            )
            try:
                send(
                    self.socket,
                    {"version": VERSION, "id": self._id, "op": op, "args": args},
                    timeout,
                )
                reply = receive(self.socket, timeout)
                if (
                    reply.get("version") != VERSION
                    or reply.get("id") != self._id
                    or type(reply.get("ok")) is not bool
                ):
                    raise ProtocolError("response does not match request")
                if not reply["ok"]:
                    error = reply["error"]
                    raise RemoteError(error["code"], error["message"], error["fatal"])
                return reply["result"]
            except RemoteError as exc:
                if exc.fatal:
                    self._stop()
                raise
            except (
                OSError,
                TimeoutError,
                ConnectionError,
                ProtocolError,
                KeyError,
            ) as exc:
                self._stop()
                raise RuntimeError(
                    f"RoboDojo worker {op} failed: {exc}; see {self.log_path}"
                ) from exc

    def _stop(self):
        self._closed = True
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        if self.process is not None:
            stop_process_group(self.process)
        if self._log is not None:
            self._log.close()
            self._log = None

    def close(self):
        if self._closed:
            return
        if self.process is not None:
            try:
                self.call("close")
                self.process.wait(timeout=10)
            except (RuntimeError, RemoteError, subprocess.TimeoutExpired):
                pass
        self._stop()

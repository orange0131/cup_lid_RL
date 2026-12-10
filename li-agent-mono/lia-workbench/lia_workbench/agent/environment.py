"""Owned composition of robotd and robot MCP; connection mode owns no devices."""

import fcntl
from dataclasses import replace
import json
from pathlib import Path
import signal
import socket
import sys
import threading
import time

from .composition import create_application


class RobotEnvironment:
    def __init__(self, config, *, compose=False):
        self.config, self.compose = config, compose
        self.application = self._daemon = self._server = self._thread = self._socket = (
            self._lock
        ) = None
        self.cleanup = []
        self.url = None
        self._closed = False

    def start(self):
        config = self.config
        config.root.mkdir(parents=True, exist_ok=True)
        try:
            if self.compose:
                if config.robotd_config is None:
                    raise ValueError("composition requires robotd_config")
                from lia_robots.daemon.config import load_instances
                from lia_robots.daemon.client import DaemonClient
                from lia_robots.daemon.launch import LaunchSpec, ManagedProcess
                from websockets.exceptions import WebSocketException

                load_instances(config.robotd_config, ",".join(config.robots))
                self._lock = (config.root / ".robot-environment.lock").open("a+")
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                command = [
                    sys.executable,
                    "-m",
                    "lia_robots.daemon",
                    "--endpoint",
                    config.endpoint,
                ]
                if config.robotd_token_file:
                    command += ["--token-file", str(config.robotd_token_file)]
                command += [
                    "daemon",
                    "run",
                    "--config",
                    str(config.robotd_config),
                    "--robots",
                    ",".join(config.robots),
                ]
                self._daemon = ManagedProcess(
                    LaunchSpec(
                        command=tuple(command),
                        startup_timeout_s=config.startup_timeout_s,
                        shutdown_timeout_s=config.shutdown_timeout_s,
                    ),
                    robot_id="mcp-environment",
                    log_path=config.root / "robotd-environment.log",
                )
                self._daemon.start()
                token = (
                    config.robotd_token_file.read_text().strip()
                    if config.robotd_token_file
                    else None
                )
                client = DaemonClient(
                    config.endpoint,
                    timeout_s=min(1.0, config.rpc_timeout_s),
                    token=token,
                )
                deadline = time.monotonic() + config.startup_timeout_s
                while True:
                    if self._daemon.poll() is not None:
                        raise RuntimeError("owned robotd exited during startup")
                    try:
                        identity = client.request("daemon.status")
                        if identity["pid"] != self._daemon.pid:
                            raise RuntimeError(
                                "robotd endpoint belongs to an existing daemon; composition refuses to attach"
                            )
                        instances = client.request("robot.list")
                        running = {
                            entry["robot_id"]
                            for entry in instances
                            if entry["state"] == "running"
                        }
                        if set(config.robots) <= running:
                            break
                    except (OSError, ConnectionError, TimeoutError, WebSocketException):
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError("robotd instances did not become ready")
                    time.sleep(0.05)
            import uvicorn
            from .mcp.server import create_app

            self._socket = socket.socket(
                socket.AF_INET6 if ":" in config.host else socket.AF_INET
            )
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._socket.bind((config.host, config.port))
            self._socket.listen(128)
            self.application = create_application(
                replace(config, port=self._socket.getsockname()[1])
            )
            self._server = uvicorn.Server(
                uvicorn.Config(
                    create_app(self.application), log_level="warning", lifespan="on"
                )
            )
            self._thread = threading.Thread(
                target=lambda: self._server.run(sockets=[self._socket]),
                daemon=True,
                name="robot-mcp-http",
            )
            self._thread.start()
            deadline = time.monotonic() + config.startup_timeout_s
            while not self._server.started:
                if not self._thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("MCP HTTP service did not become ready")
                time.sleep(0.01)
            address = (
                config.public_url
                or f"http://{config.host}:{self._socket.getsockname()[1]}"
            )
            self.url = address.rstrip("/") + "/mcp"
            self.monitor_url = (
                address.rstrip("/") + "/index.html#agents" if config.web_dir else None
            )
            return self
        except BaseException as error:
            self.close()
            if any(item.get("error") for item in self.cleanup):
                error.add_note("rollback: " + json.dumps(self.cleanup))
            raise

    def health(self):
        if self._daemon is not None and self._daemon.poll() is not None:
            raise RuntimeError("owned robotd exited")
        if self._thread is not None and not self._thread.is_alive():
            raise RuntimeError("MCP HTTP service exited")
        return dict(
            mcp_connected=bool(self._server and self._server.started),
            daemon_owned=self.compose,
            worker_constructed=self.compose,
            feedback_ready=False,
            control_prepared=False,
        )

    def close(self):
        if self._closed:
            return self.cleanup
        self._closed = True
        for name, close in (
            ("control_sessions", self.application.close if self.application else None),
            ("mcp", self._close_http),
            ("owned_robotd", self._daemon.close if self._daemon else None),
        ):
            if close:
                try:
                    close()
                    self.cleanup.append(
                        dict(resource=name, cleaned=True, device_stop_proven=False)
                    )
                except Exception as error:
                    self.cleanup.append(
                        dict(
                            resource=name,
                            cleaned=False,
                            error=str(error),
                            device_stop_proven=False,
                        )
                    )
        if self._lock:
            self._lock.close()
        return self.cleanup

    def _close_http(self):
        if self._server:
            self._server.should_exit = True
        if self._thread:
            self._thread.join(self.config.shutdown_timeout_s)
            if self._thread.is_alive():
                raise TimeoutError("MCP shutdown timed out")
        if self._socket:
            self._socket.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


def serve(config, *, compose=False):
    stopped = threading.Event()
    previous = {
        sig: signal.signal(sig, lambda *_: stopped.set())
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    environment = RobotEnvironment(config, compose=compose)
    try:
        environment.start()
        print(
            json.dumps(
                dict(
                    mcp=environment.url,
                    monitor=environment.monitor_url,
                    **environment.health(),
                )
            ),
            flush=True,
        )
        while not stopped.wait(0.1):
            environment.health()
    finally:
        cleanup = environment.close()
        print(json.dumps(dict(cleanup=cleanup)), flush=True)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 1 if any(item.get("error") for item in cleanup) else 0

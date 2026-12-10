"""Manage embodiment workers and route connections by instance ID."""

from dataclasses import dataclass, field
import multiprocessing
import os
from pathlib import Path
import tempfile
import threading
import time

from websockets.exceptions import ConnectionClosed

from ..rpc.codec import VERSION, pack, unpack
from ..rpc.image_codec import transport_options
from ..rpc.image_codecs import validate_backend
from ..rpc.image_negotiation import allowed_transports
from ..rpc.errors import error_value
from ..rpc.transport import dial, endpoint_parts, listen, positive
from ..core.paths import lia_home
from .config import RobotInstance, instances_from_payload
from .logs import RuntimeLogs
from .worker import run_worker


@dataclass
class _Worker:
    instance: RobotInstance
    process: object
    stop: object
    endpoint: str
    state: str = "starting"
    fault: str | None = None
    connections: set = field(default_factory=set)


class RobotDaemon:
    def __init__(
        self,
        robots: dict[str, RobotInstance] | None = None,
        *,
        endpoint,
        heartbeat_s=1.0,
        startup_timeout_s=30.0,
        shutdown_timeout_s=10.0,
        ssl_context=None,
        token=None,
        stop_event=None,
        image_transport="raw",
        image_encoder="x264",
        image_transports=None,
    ):
        self.image_transport = transport_options(image_transport)["codec"]
        self.image_encoder = validate_backend(image_encoder)
        self.image_transports = allowed_transports(image_transport, image_transports)
        self.robots = dict(robots or {})
        self.endpoint = endpoint
        self.heartbeat_s = positive(heartbeat_s, "heartbeat_s")
        self.startup_timeout_s = positive(startup_timeout_s, "startup_timeout_s")
        self.shutdown_timeout_s = positive(shutdown_timeout_s, "shutdown_timeout_s")
        self._ssl, self._token = ssl_context, token
        self._workers = {}
        self._next_worker = 0
        self._connections = set()
        self._lock = threading.RLock()
        self._lifecycle = threading.RLock()
        self._listener = self._thread = self._directory = self._logs = None
        self._closed = False
        self._stopped = stop_event if stop_event is not None else threading.Event()

    def start(self):
        if self._directory is not None or self._closed:
            raise RuntimeError("daemon instances may be started only once")
        home = lia_home()
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        runtime = home / "run"
        runtime.mkdir(mode=0o700, exist_ok=True)
        self._directory = tempfile.TemporaryDirectory(prefix="d-", dir=runtime)
        self._logs = RuntimeLogs(self._directory.name, secret=self._token)
        try:
            self._listener, self.endpoint = listen(
                self._handle,
                self.endpoint,
                heartbeat_s=self.heartbeat_s,
                ssl_context=self._ssl,
                token=self._token,
            )
            if self.robots:
                self.start_robots(self.robots)
            self._thread = threading.Thread(
                target=self._listener.serve_forever, daemon=True, name="robotd"
            )
            self._thread.start()
            self._logs.write("daemon ready")
            return self
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(str(cleanup_error))
            raise

    def start_robots(self, robots):
        with self._lifecycle:
            if self._closed or self._stopped.is_set() or self._directory is None:
                raise RuntimeError("daemon is not running")
            if not isinstance(robots, dict) or not robots:
                raise ValueError("robots must be a non-empty mapping")
            resolved = {
                name: instance.resolved(name) for name, instance in robots.items()
            }
            with self._lock:
                for name in resolved:
                    if name in self._workers:
                        previous = self._workers[name]
                        if previous.process.is_alive():
                            raise ValueError(f"robot {name!r} is already running")
                        if previous.state != "stopped":
                            raise RuntimeError(
                                f"robot {name!r} failed; device stop is unconfirmed"
                            )
            context = multiprocessing.get_context("spawn")
            created = []
            try:
                for name, instance in resolved.items():
                    parent, child = context.Pipe(duplex=False)
                    stopping, stop = context.Pipe(duplex=False)
                    self._next_worker += 1
                    socket = Path(self._directory.name) / f"{self._next_worker}.sock"
                    endpoint = socket.as_uri().replace("file://", "unix://", 1)
                    process = context.Process(
                        target=run_worker,
                        name=f"robot-{name}",
                        args=(
                            instance,
                            name,
                            endpoint,
                            self.heartbeat_s,
                            stopping,
                            child,
                            self._logs.robot_path(name),
                            "raw",
                            self.image_encoder,
                            self.image_transports,
                        ),
                    )
                    worker = _Worker(instance, process, stop, endpoint)
                    try:
                        process.start()
                    except BaseException:
                        parent.close()
                        stop.close()
                        raise
                    finally:
                        child.close()
                        stopping.close()
                    with self._lock:
                        self._workers[name] = worker
                    created.append(name)
                    self._logs.write(f"robot {name!r} starting pid={process.pid}")
                    try:
                        launch_timeout = (
                            instance.launch.startup_timeout_s + 5
                            if instance.launch
                            else 0
                        )
                        deadline = (
                            time.monotonic() + self.startup_timeout_s + launch_timeout
                        )
                        while not parent.poll(0.1):
                            if self._stopped.is_set():
                                raise RuntimeError(
                                    "daemon shutdown requested during startup"
                                )
                            if time.monotonic() >= deadline:
                                raise TimeoutError(f"worker {name} did not start")
                        result = parent.recv()
                        if "error" in result:
                            raise RuntimeError(
                                f"worker {name}: {self._logs.redact(result['error'])}"
                            )
                        with self._lock:
                            worker.state = "running"
                        self._logs.write(f"robot {name!r} ready")
                    except BaseException as error:
                        worker.fault = self._logs.redact(str(error))
                        worker.state = "failed"
                        raise
                    finally:
                        parent.close()
            except BaseException as error:
                for name in reversed(created):
                    try:
                        self._stop_worker(name)
                    except Exception as cleanup_error:
                        error.add_note(str(cleanup_error))
                raise

    def _refresh(self, name, worker):
        if worker.state in {"running", "starting"} and not worker.process.is_alive():
            worker.state = "failed"
            worker.fault = (
                f"worker exited ({worker.process.exitcode}); device stop is unconfirmed"
            )
            self._logs.write(f"robot {name!r} {worker.fault}")

    def status(self):
        with self._lock:
            records = list(self._workers.items())
            for name, worker in records:
                self._refresh(name, worker)
        result = {}
        for name, worker in records:
            row = dict(
                robot_id=name,
                robot_type=worker.instance.robot_type,
                state=worker.state,
                pid=worker.process.pid,
                running=worker.process.is_alive(),
                exitcode=worker.process.exitcode,
                device_state="unknown",
                controller=None,
                fault=worker.fault,
                clients=[],
            )
            if row["running"] and worker.state == "running":
                try:
                    with dial(
                        worker.endpoint, timeout_s=1, heartbeat_s=self.heartbeat_s
                    ) as connection:
                        connection.send(pack({"version": VERSION, "op": "inspect"}))
                        row.update(unpack(connection.recv(timeout=1)))
                except Exception:
                    row["fault"] = row["fault"] or "worker status unavailable"
            result[name] = row
        return result

    def _stop_worker(self, name):
        with self._lock:
            worker = self._workers[name]
            if worker.state == "stopped":
                return
            self._refresh(name, worker)
            failed = worker.state == "failed"
            worker.state = "stopping"
            connections = list(worker.connections)
        for connection in connections:
            connection.close(code=1001, reason="robot instance stopping")
        try:
            worker.stop.send_bytes(b"stop")
        except (BrokenPipeError, OSError):
            pass
        finally:
            worker.stop.close()
        launch_timeout = (
            worker.instance.launch.shutdown_timeout_s + 5
            if worker.instance.launch
            else 0
        )
        worker.process.join(self.shutdown_timeout_s + launch_timeout)
        forced = worker.process.is_alive()
        if forced:
            worker.process.terminate()
            worker.process.join(3)
            if worker.process.is_alive():
                worker.process.kill()
                worker.process.join(3)
        with self._lock:
            if failed or forced or worker.process.exitcode != 0:
                worker.state = "failed"
                worker.fault = (
                    worker.fault
                    or f"worker shutdown failed ({worker.process.exitcode}); device stop is unconfirmed"
                )
                self._logs.write(f"robot {name!r} {worker.fault}")
                raise RuntimeError(f"robot {name!r}: {worker.fault}")
            worker.state = "stopped"
            self._logs.write(f"robot {name!r} stopped")

    def stop_robot(self, robot_id):
        with self._lifecycle:
            if self._closed:
                raise RuntimeError("daemon is closing")
            self._stop_worker(robot_id)

    def _manage(self, operation, args):
        allowed = {
            "daemon.status": set(),
            "robot.list": set(),
            "robot.status": {"robot_id"},
            "robot.start": {"robots"},
            "robot.stop": {"robot_id"},
            "client.list": {"robot_id"},
            "route.list": {"robot_id"},
            "logs": {"robot_id", "tail", "cursor"},
        }
        if (
            operation not in allowed
            or not isinstance(args, dict)
            or set(args) != allowed[operation]
        ):
            raise ValueError("unknown management operation or invalid arguments")
        if operation == "robot.start":
            self.start_robots(instances_from_payload(args["robots"]))
            return None
        if operation == "robot.stop":
            self.stop_robot(args["robot_id"])
            return None
        robot_id = args.get("robot_id")
        if robot_id is not None:
            with self._lock:
                if robot_id not in self._workers:
                    raise KeyError(robot_id)
        if operation == "logs":
            return self._logs.read(**args)
        rows = self.status()
        if operation == "daemon.status":
            return {
                "endpoint": self.endpoint,
                "state": "running",
                "pid": os.getpid(),
                "robots": len(rows),
                "running_robots": sum(row["running"] for row in rows.values()),
                "clients": sum(len(row["clients"]) for row in rows.values()),
            }
        if operation == "robot.status":
            return {
                key: value for key, value in rows[robot_id].items() if key != "clients"
            }
        selected = [
            row for name, row in rows.items() if robot_id is None or name == robot_id
        ]
        if operation == "robot.list":
            return [
                {key: value for key, value in row.items() if key != "clients"}
                for row in selected
            ]
        if operation == "client.list":
            return [client for row in selected for client in row["clients"]]
        return [
            {"client_session": row["controller"], "robot_id": row["robot_id"]}
            for row in selected
            if row["controller"] is not None
        ]

    def _handle(self, connection):
        upstream = relay = worker = None
        with self._lock:
            if self._closed:
                return
            self._connections.add(connection)
        try:
            hello = unpack(connection.recv(timeout=5))
            if isinstance(hello, dict) and "op" in hello:
                try:
                    if (
                        set(hello) != {"version", "op", "args"}
                        or hello["version"] != VERSION
                    ):
                        raise ValueError("invalid management request")
                    result = self._manage(hello["op"], hello["args"])
                    response = {"result": result}
                except Exception as error:
                    response = {"error": error_value(error)}
                    response["error"]["message"] = self._logs.redact(
                        response["error"]["message"]
                    )
                connection.send(pack(response))
                return
            if (
                not isinstance(hello, dict)
                or set(hello)
                not in (
                    {"version", "robot_id"},
                    {"version", "robot_id", "image_transport"},
                )
                or hello["version"] != VERSION
            ):
                raise ValueError("unknown robot_id or protocol version")
            with self._lock:
                worker = self._workers[hello["robot_id"]]
                if worker.state != "running" or not worker.process.is_alive():
                    raise ConnectionError("worker is not running")
                worker.connections.add(connection)
            upstream = dial(worker.endpoint, heartbeat_s=self.heartbeat_s, timeout_s=5)
            source = connection.remote_address
            hello["source"] = (
                ":".join(map(str, source))
                if isinstance(source, tuple)
                else str(source or "unix")
            )
            upstream.send(pack(hello))

            def replies():
                try:
                    for response in upstream:
                        connection.send(response)
                except ConnectionClosed:
                    pass
                finally:
                    connection.close(code=1011, reason="worker connection ended")

            relay = threading.Thread(target=replies, daemon=True)
            relay.start()
            for request in connection:
                upstream.send(request)
        except (ConnectionClosed, TimeoutError):
            pass
        except Exception:
            connection.close(code=1008, reason="invalid request or unavailable robot")
        finally:
            if upstream:
                upstream.close()
            if relay:
                relay.join(timeout=2)
            with self._lock:
                self._connections.discard(connection)
                if worker:
                    worker.connections.discard(connection)

    def close(self):
        self._stopped.set()
        with self._lifecycle:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                connections = list(self._connections)
            if self._listener:
                self._listener.shutdown()
            for connection in connections:
                connection.close()
            failures = []
            for name, worker in self._workers.items():
                was_alive = worker.process.is_alive()
                try:
                    self._stop_worker(name)
                except Exception as error:
                    if was_alive:
                        failures.append(str(error))
            if self._thread:
                self._thread.join(timeout=2)
            if self._listener:
                _, path = endpoint_parts(self.endpoint)
                if path:
                    Path(path).unlink(missing_ok=True)
            if self._directory:
                self._directory.cleanup()
            if failures:
                raise RuntimeError("; ".join(failures))

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()

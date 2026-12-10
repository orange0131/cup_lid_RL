"""A device-owning host; transport callbacks never wait for a control period."""

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import logging
import queue
import threading
import time
import uuid

from inspect_robots.errors import EmbodimentFault, SafetyAbort
from inspect_robots.scene import Scene
from inspect_robots.types import Action
from websockets.exceptions import ConnectionClosed

from ..core.control import CommandScope
from ..rpc.codec import VERSION, pack, unpack
from ..rpc.image_codec import (
    ImageEncoder,
    transport_options,
)
from ..rpc.image_codecs import validate_backend
from ..rpc.image_negotiation import DISCOVER, ImageNegotiation, allowed_transports
from ..rpc.errors import ControlBusyError, error_value
from ..rpc.transport import endpoint_parts, listen


class EmbodimentServer:
    def __init__(
        self,
        body,
        *,
        robot_id,
        endpoint,
        heartbeat_s=1.0,
        ssl_context=None,
        token=None,
        image_transport="raw",
        image_encoder="x264",
        image_transports=None,
    ):
        self.image_transport = transport_options(image_transport)["codec"]
        self.image_encoder = validate_backend(image_encoder)
        self.image_transports = allowed_transports(image_transport, image_transports)
        self._images = ImageNegotiation(
            self.image_transports,
            self.image_encoder,
            body.info.observation_space.cameras,
        )
        self.body, self.robot_id = body, robot_id
        self._lock = threading.RLock()
        self._stop_lock = threading.Lock()
        self._owner = None
        self._generation = 0
        self._active = False
        self._scope = None
        self._stopping = 0
        self._release = False
        self._ready = False
        self._observing = 0
        self._fault = None
        self._closed = False
        self._connections = set()
        self._handlers = set()
        self._sessions = {}
        self._log = logging.getLogger(__name__)
        self._calls = ThreadPoolExecutor(1, thread_name_prefix="embodiment")
        self._stops = ThreadPoolExecutor(1, thread_name_prefix="stop")
        self._reads = ThreadPoolExecutor(4, thread_name_prefix="read")
        self._read_slots = threading.BoundedSemaphore(4)
        self._listener, self.endpoint = listen(
            self._handle,
            endpoint,
            heartbeat_s=heartbeat_s,
            ssl_context=ssl_context,
            token=token,
        )
        self._thread = threading.Thread(
            target=self._listener.serve_forever, daemon=True
        )

    def start(self):
        self._thread.start()
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()

    def _describe(self):
        return dict(
            version=VERSION,
            robot_id=self.robot_id,
            info=self.body.info,
            model=self.body.model,
            native_streams=dict(self.body.native_streams),
            command_inputs=dict(self.body.command_inputs),
            hold_tolerances=dict(getattr(self.body, "hold_tolerances", {})),
        )

    def snapshot(self):
        with self._lock:
            return {
                "controller": self._owner,
                "device_state": "unknown",
                "fault": self._fault,
                "clients": [
                    {
                        "session_id": session,
                        "source": source,
                        "robot_id": self.robot_id,
                        "has_control": session == self._owner,
                    }
                    for session, source in self._sessions.items()
                ],
            }

    def _handle(self, connection):
        session = uuid.uuid4().hex
        pending = set()
        pending_lock = threading.Lock()
        replies = queue.Queue(maxsize=8)
        finished = threading.Event()
        encoder = sender = None
        with self._lock:
            if self._closed:
                return
            self._connections.add(connection)
            self._handlers.add(threading.current_thread())

        def send_replies():
            try:
                while not finished.is_set():
                    try:
                        request_id, method, future = replies.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    try:
                        result = future.result()
                    except Exception as error:
                        self._log.warning("call failed: %s", type(error).__name__)
                        response = {"id": request_id, "error": error_value(error)}
                    else:
                        if encoder is not None:
                            if method == "reset":
                                encoder.reset()
                            result = encoder.encode(result)
                        response = {"id": request_id, "result": result}
                    try:
                        payload = pack(response)
                    except Exception as error:
                        if encoder is not None:
                            raise
                        payload = pack({"id": request_id, "error": error_value(error)})
                    connection.send(payload)
                    with pending_lock:
                        pending.discard(request_id)
            except Exception as error:
                self._log.warning("reply transport failed: %s", type(error).__name__)
                connection.close(code=1011, reason="reply encoding or send failed")
            finally:
                if encoder is not None:
                    encoder.close()

        def reply(request_id, method, future):
            if finished.is_set():
                return
            try:
                replies.put_nowait((request_id, method, future))
            except queue.Full:
                connection.close(code=1011, reason="reply queue exhausted")

        try:
            hello = unpack(connection.recv(timeout=5))
            if hello == {"version": VERSION, "op": "inspect"}:
                connection.send(pack(self.snapshot()))
                return
            if (
                not isinstance(hello, dict)
                or not {"version", "robot_id"} <= set(hello)
                or set(hello) - {"version", "robot_id", "source", "image_transport"}
                or hello["version"] != VERSION
                or hello["robot_id"] != self.robot_id
            ):
                raise ValueError("unsupported protocol version or unknown robot_id")
            if hello.get("image_transport") == DISCOVER:
                connection.send(
                    pack(
                        {
                            "version": VERSION,
                            "robot_id": self.robot_id,
                            "image_capabilities": self._images.capabilities(),
                        }
                    )
                )
                selection = unpack(connection.recv(timeout=5))
                if not isinstance(selection, dict) or set(selection) != {
                    "image_transport"
                }:
                    raise ValueError("invalid image transport selection")
                hello["image_transport"] = selection["image_transport"]
            description = self._describe()
            if "image_transport" in hello:
                options = self._images.select(hello["image_transport"])
                description["image_transport"] = options
                if options["codec"] != "raw":
                    description.update(self._images.confirmation(options))
                    encoder = ImageEncoder(
                        self.body.info.observation_space.cameras,
                        codec=options["codec"],
                        options=options,
                        encoder=description.get("image_encoder"),
                    )
            with self._lock:
                self._sessions[session] = str(
                    hello.get("source", connection.remote_address or "unix")
                )
            self._log.info("session %s connected", session)
            connection.send(pack(description))
            sender = threading.Thread(
                target=send_replies, daemon=True, name="image-replies"
            )
            sender.start()
            for message in connection:
                request = unpack(message)
                if (
                    not isinstance(request, dict)
                    or set(request) != {"id", "method", "args"}
                    or type(request["id"]) is not int
                    or request["id"] < 0
                    or not isinstance(request["method"], str)
                    or not isinstance(request["args"], dict)
                ):
                    raise ValueError("invalid remote request")
                request_id = request["id"]
                with pending_lock:
                    if request_id in pending or len(pending) >= 8:
                        raise ValueError(
                            "duplicate request or too many outstanding requests"
                        )
                    pending.add(request_id)
                try:
                    future = self._submit(session, request["method"], request["args"])
                except Exception as error:
                    future = Future()
                    future.set_exception(error)
                    reply(request_id, request["method"], future)
                else:
                    future.add_done_callback(
                        lambda f, rid=request_id, method=request["method"]: reply(
                            rid, method, f
                        )
                    )
        except (ConnectionClosed, TimeoutError):
            pass
        except Exception as error:
            try:
                connection.close(code=1008, reason=str(error)[:100])
            except ConnectionClosed:
                pass
        finally:
            finished.set()
            with self._lock:
                self._connections.discard(connection)
                removed = self._sessions.pop(session, None)
                if removed is not None:
                    self._log.info("session %s disconnected", session)
                if self._owner == session and not self._closed:
                    self._generation += 1
                    self._release = True
                    self._stopping += 1
                    self._stops.submit(self._stop, True)
            connection.close()
            if sender is not None:
                sender.join()
            elif encoder is not None:
                encoder.close()
            with self._lock:
                self._handlers.discard(threading.current_thread())

    def _submit(self, session, method, args):
        allowed = {
            "reset": {"scene", "seed"},
            "step": {"action"},
            "route": {"source"},
            "stop": set(),
            "close": set(),
            "get_observation": set(),
            "now_ns": set(),
            "clock_id": set(),
            "wait_until": {"time_ns", "timeout_s"},
        }
        if method not in allowed or set(args) != allowed[method]:
            raise ValueError("unknown method or invalid arguments")
        if method == "reset" and (
            not isinstance(args["scene"], Scene)
            or (args["seed"] is not None and type(args["seed"]) is not int)
        ):
            raise ValueError("reset requires Scene and an integer or absent seed")
        if method == "step" and not isinstance(args["action"], Action):
            raise ValueError("step requires Action")
        with self._lock:
            if self._closed:
                raise ConnectionError("embodiment server is closing")
            if method in {"get_observation", "now_ns", "clock_id", "wait_until"}:
                if not self._ready:
                    raise RuntimeError(
                        "observations and clock are available after a successful reset"
                    )
                if method == "get_observation" and self._fault:
                    raise EmbodimentFault(self._fault)
                if not self._read_slots.acquire(blocking=False):
                    raise ControlBusyError("too many read calls")
                if method == "get_observation":
                    self._observing += 1
                future = self._reads.submit(self._read, session, method, args)
                future.add_done_callback(lambda _: self._finish_read(method))
                return future
            if method == "close" and self._owner != session:
                future = Future()
                future.set_result(None)
                return future
            if self._owner is not None and self._owner != session:
                raise ControlBusyError("embodiment already has a control session")
            if self._release:
                raise ControlBusyError("previous control session is stopping")
            if method in {"stop", "close"}:
                self._generation += 1
                if method == "close":
                    self._release = True
                self._stopping += 1
                return self._stops.submit(self._stop, True)
            if self._fault:
                raise EmbodimentFault(self._fault)
            if self._active or self._stopping:
                raise ControlBusyError(
                    "only one ordinary embodiment call may run at a time"
                )
            if method == "reset":
                if self._observing:
                    raise ControlBusyError("observation reads must finish before reset")
                if self._owner != session:
                    self._log.info("session %s acquired control", session)
                self._owner = session
                self._ready = False
            elif self._owner != session or not self._ready:
                raise SafetyAbort("reset must acquire control before step or route")
            self._active = True
            self._scope = CommandScope()
            generation = self._generation
            return self._calls.submit(self._execute, session, generation, method, args)

    def _execute(self, session, generation, method, args):
        try:
            with self._lock:
                if self._generation != generation or self._owner != session:
                    raise SafetyAbort("call cancelled by stop or session closure")
            with self._scope.activate():
                if method == "reset":
                    result = self.body.reset(**args)
                elif method == "step":
                    result = self.body.step(**args)
                else:
                    result = self.body.route(**args)
            with self._lock:
                if self._generation != generation:
                    raise SafetyAbort("call interrupted by stop or session closure")
                if method == "reset":
                    self._ready = True
            return result
        finally:
            with self._lock:
                interrupted = self._generation != generation
            if interrupted:
                try:
                    self._stop()
                except Exception:
                    pass
            with self._lock:
                self._active = False
                self._finish_release()

    def _stop(self, reserved=False):
        if not reserved:
            with self._lock:
                self._stopping += 1
        with self._stop_lock:
            try:
                with self._lock:
                    scope = self._scope
                if scope is not None:
                    scope.cancel()
                self.body.stop()
            except Exception as error:
                with self._lock:
                    self._fault = f"remote stop unconfirmed: {error}"
                self._log.error("stop unconfirmed: %s", type(error).__name__)
                raise EmbodimentFault(self._fault) from error
            else:
                with self._lock:
                    self._fault = None
            finally:
                with self._lock:
                    self._stopping -= 1
                    self._finish_release()

    def _finish_release(self):
        if self._release and not self._active and not self._stopping:
            self._log.info("session %s released control", self._owner)
            self._owner = None
            self._release = False

    def _finish_read(self, method):
        with self._lock:
            if method == "get_observation":
                self._observing -= 1
            self._read_slots.release()

    def _read(self, session, method, args):
        with self._lock:
            if session not in self._sessions:
                raise ConnectionError("session closed")
        if method == "get_observation":
            return self.body.get_observation()
        if method == "clock_id":
            return self.body.clock.id
        if method == "now_ns":
            return self.body.clock.now_ns()
        from ..rpc.transport import positive

        positive(args["timeout_s"], "timeout_s")
        if type(args["time_ns"]) is not int:
            raise ValueError("time_ns must be an integer")
        deadline = time.monotonic() + args["timeout_s"]
        clock = self.body.clock
        previous = clock.now_ns()
        while not self._closed:
            with self._lock:
                if session not in self._sessions:
                    raise ConnectionError("session closed")
            now = clock.now_ns()
            if now < previous:
                return False
            if now >= args["time_ns"]:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("remote clock did not reach the requested time")
            interval = min(remaining, 0.05)
            try:
                if not clock.wait_until(
                    min(args["time_ns"], now + round(interval * 1e9)),
                    timeout_s=interval,
                ):
                    return False
            except TimeoutError:
                time.sleep(min(0.01, max(0, deadline - time.monotonic())))
            previous = now
        raise ConnectionError("embodiment server is closing")

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            connections = list(self._connections)
            handlers = list(self._handlers)
        self._listener.shutdown()
        for connection in connections:
            connection.close()
        try:
            self._stop()
        finally:
            self._calls.shutdown(wait=True, cancel_futures=True)
            self._stops.shutdown(wait=True)
            self._reads.shutdown(wait=True, cancel_futures=True)
            for handler in handlers:
                handler.join()
            self.body.close()
            if self._thread.is_alive():
                self._thread.join(timeout=2)
            _, path = endpoint_parts(self.endpoint)
            if path:
                Path(path).unlink(missing_ok=True)

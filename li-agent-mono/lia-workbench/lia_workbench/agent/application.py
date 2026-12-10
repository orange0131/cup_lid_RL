"""Transport-neutral robot sessions and operations, independent of experiments."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
import time
import uuid
from urllib.parse import quote

from .contracts import Admissions, EventSink, Control, RobotCatalog, Conflict
from .redaction import redact


class OperationError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass
class Session:
    id: str
    robot_id: str
    principal: str
    deadline: float
    process: Control | None = None
    active: str | None = None
    generation: int = 0
    stopping: bool = False
    closing: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)


class RobotApplication:
    def __init__(
        self,
        config,
        *,
        admissions: Admissions,
        recording: EventSink,
        control_factory,
        catalog: RobotCatalog,
        monitor=None,
    ):
        self.config = config
        self._store = admissions
        self._recording = recording
        self._control_factory, self._catalog = control_factory, catalog
        self.monitor = monitor
        self._sessions = {}
        self._robot_slots = {}
        self._lock = threading.Lock()
        self._shutdown = threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=max(4, 2 * len(config.robots)))
        self._events = []
        self._event_lock = threading.Lock()
        self._operation_calls = {}
        self._feedback = {}
        self._observations = {}
        self._watcher = threading.Thread(target=self._watch, daemon=True)
        self._watcher.start()

    def _emit(self, event):
        event = redact({"received_at": time.time(), **event})
        self._recording.submit(event)
        if self.monitor is not None:
            self.monitor.native(event)
        with self._event_lock:
            self._events.append(event)
            if len(self._events) > 1024:
                del self._events[:256]

    def _session(self, identity, principal, *, closed=False):
        session = self._sessions.get(identity)
        if session is None or session.principal != principal:
            raise OperationError("not_found", "control session not found")
        if not closed and (
            session.closing.is_set() or session.deadline <= time.monotonic()
        ):
            raise OperationError(
                "closed", "control session is closed or expired; open a new session"
            )
        return session

    def _status(self, session):
        value = (
            session.process.status()
            if session.process
            else dict(phase="open", stop_confirmed=None, released=True)
        )
        return (
            dict(
                **value,
                lease_remaining_s=max(0, session.deadline - time.monotonic()),
                robot_id=session.robot_id,
            )
            if "robot_id" not in value
            else dict(
                **value, lease_remaining_s=max(0, session.deadline - time.monotonic())
            )
        )

    def call(self, name, arguments, principal="local"):
        call_id = uuid.uuid4().hex
        result = None
        started = time.monotonic()
        stopping = name in ("robot_stop", "operation_cancel", "control_close")
        diagnostic = name in (
            "control_status",
            "operation_status",
            "recording_status",
            "recording_events",
            "recording_artifacts",
        )
        try:
            try:
                self._emit(
                    dict(
                        event="tool.started",
                        call_id=call_id,
                        principal=principal,
                        name=name,
                        arguments=arguments,
                    )
                )
            except Exception:
                if not (stopping or diagnostic):
                    raise
            result = self._dispatch(name, dict(arguments), principal, call_id)
        except Exception as error:
            code = (
                error.code
                if isinstance(error, OperationError)
                else "conflict"
                if isinstance(error, Conflict)
                else "invalid_argument"
                if isinstance(error, (ValueError, TypeError, KeyError))
                else "unavailable"
                if isinstance(error, (ConnectionError, OSError))
                else "execution_failed"
            )
            result = {"error": {"code": code, "message": str(error)}}
        result = {
            **result,
            "call_id": call_id,
            "recording_id": result.get("recording_id", self._recording.id),
        }
        if name == "robot_observe" and "error" not in result:
            identity = result["session_id"]
            result["images"] = [
                {
                    **image,
                    "url": f"/api/monitor/sessions/{identity}/images/{quote(image['camera'], safe='')}",
                }
                for image in result.get("images", [])
            ]
            self._observations[identity] = result
        recorded = (
            {
                **result,
                "images": [
                    {key: value for key, value in image.items() if key != "data"}
                    for image in result["images"]
                ],
            }
            if "images" in result
            else result
        )
        if name == "recording_events" and "events" in result:
            recorded = {
                key: value for key, value in result.items() if key != "events"
            } | {"event_count": len(result["events"])}
        try:
            self._emit(
                dict(
                    event="tool.failed" if "error" in result else "tool.completed",
                    call_id=call_id,
                    principal=principal,
                    name=name,
                    result=recorded,
                    duration_s=time.monotonic() - started,
                )
            )
        except Exception as error:
            result["recording_error"] = str(error)
        return result

    def reject(self, name, arguments, principal, message, code="invalid_argument"):
        result = dict(
            call_id=uuid.uuid4().hex,
            recording_id=self._recording.id,
            error=dict(code=code, message=message),
        )
        self._emit(
            dict(
                event="tool.rejected",
                name=name,
                arguments=arguments,
                principal=principal,
                **result,
            )
        )
        return result

    def _dispatch(self, name, args, principal, call_id):
        if name == "robots_list":
            return {"robots": self._catalog.list()}
        if name == "robot_describe":
            robot_id = args["robot_id"]
            if robot_id not in self.config.robots:
                raise OperationError("not_found", "robot is not allowed")
            return {"robot_id": robot_id, **self._catalog.describe(robot_id)}
        if name == "control_open":
            if self._shutdown.is_set():
                raise OperationError("closed", "service is shutting down")
            robot_id = args["robot_id"]
            if robot_id not in self.config.robots:
                raise OperationError("not_found", "robot is not allowed")
            identity = uuid.uuid4().hex
            session = Session(
                identity, robot_id, principal, time.monotonic() + self.config.lease_s
            )
            with self._lock:
                if len(self._sessions) >= 128:
                    raise OperationError("busy", "control session capacity exhausted")
                self._sessions[identity] = session
            return dict(
                session_id=identity,
                robot_id=robot_id,
                phase="open",
                lease_s=self.config.lease_s,
                renewal="successful authenticated session tools or control_renew",
                prepare_effects=self.config.robots[robot_id].prepare_effects,
            )
        if name == "operation_status":
            operation = self._store.get(args["operation_id"], principal)
            if operation is None:
                raise OperationError("not_found", "operation not found")
            return (
                {**operation, **self._feedback.get(operation["operation_id"], {})}
                if operation["state"] in ("accepted", "running")
                else operation
            )
        if name == "operation_cancel":
            operation = self._store.get(args["operation_id"], principal)
            if operation is None:
                raise OperationError("not_found", "operation not found")
            if operation["state"] not in ("accepted", "running"):
                return operation
            session = self._session(operation["session_id"], principal)
            return self._stop(session, expected_operation=operation["operation_id"])
        if name == "recording_status":
            return self._recording.status()
        if name == "recording_events":
            with self._event_lock:
                return {
                    "events": [
                        event
                        for event in self._events
                        if event.get("principal") == principal
                    ][-min(200, args.get("limit", 50)) :],
                    "history_window": True,
                }
        if name == "recording_artifacts":
            return {"artifacts": self.artifacts(principal)}
        if name in ("control_prepare", "robot_move_joints", "robot_execute_plan"):
            previous = self._store.lookup(
                principal,
                args["session_id"],
                name,
                args["request_key"],
                {
                    key: value
                    for key, value in args.items()
                    if key not in ("session_id", "request_key")
                },
            )
            if previous is not None:
                return previous
        session = self._session(
            args.pop("session_id"),
            principal,
            closed=name in ("control_close", "control_status"),
        )
        if name == "control_status":
            return (
                dict(session_id=session.id, **self._status(session))
                if session.process is None
                else self._status(session)
            )
        if name == "control_close":
            return self._close_session(session)
        if name == "control_renew":
            self._renew(session)
            return (
                dict(
                    session_id=session.id,
                    lease_s=self.config.lease_s,
                    **self._status(session),
                )
                if session.process is None
                else dict(lease_s=self.config.lease_s, **self._status(session))
            )
        if name == "robot_stop":
            result = self._stop(session)
            self._renew(session)
            return result
        if name in ("control_prepare", "robot_move_joints", "robot_execute_plan"):
            if self._shutdown.is_set():
                raise OperationError("closed", "service is shutting down")
            if name == "control_prepare":
                with self._lock:
                    owner = self._robot_slots.get(session.robot_id)
                    if owner is not None and owner != session.id:
                        raise OperationError(
                            "busy",
                            "robot is preparing or controlled by another session",
                        )
                    self._robot_slots[session.robot_id] = session.id
            key = args.pop("request_key")
            operation, created = self._store.accept(
                principal, session.id, name, key, args
            )
            if not created:
                return operation
            with session.lock:
                if session.closing.is_set():
                    self._store.update(
                        operation["operation_id"],
                        state="rejected",
                        error="session closed before dispatch",
                    )
                    raise OperationError("closed", "session closed before dispatch")
                if session.active is not None or session.stopping:
                    self._store.update(
                        operation["operation_id"],
                        state="rejected",
                        error="another operation is active",
                    )
                    raise OperationError("busy", "another operation is active")
                if name != "control_prepare" and (
                    session.process is None
                    or session.process.status()["phase"] != "ready"
                ):
                    self._store.update(
                        operation["operation_id"],
                        state="rejected",
                        error="control must be prepared",
                    )
                    raise OperationError(
                        "not_ready", "control must be explicitly prepared"
                    )
                session.active = operation["operation_id"]
                generation = session.generation
                self._operation_calls[operation["operation_id"]] = call_id
            self._renew(session)
            self._pool.submit(
                self._operate, session, operation, args, call_id, generation
            )
            return operation
        if session.process is None or session.process.status()["phase"] not in (
            "ready",
            "moving",
        ):
            raise OperationError("not_ready", "prepare control before robot operations")
        methods = {
            "robot_observe": "observe",
            "robot_fk": "fk",
            "robot_ik": "ik",
            "robot_plan": "plan",
        }
        if name not in methods:
            raise ValueError("unknown tool")
        if name == "robot_observe":
            args["max_image_bytes"] = min(
                args.get("max_image_bytes", self.config.max_image_bytes),
                self.config.max_image_bytes,
            )
            args["max_image_edge"] = min(
                args.get("max_image_edge", self.config.max_image_edge),
                self.config.max_image_edge,
            )
        result = session.process.request(
            methods[name],
            args,
            timeout_s=self.config.robots[session.robot_id].operation_timeout_s,
        )
        self._renew(session)
        return dict(session_id=session.id, **result)

    def _renew(self, session):
        if session.closing.is_set() or session.deadline <= time.monotonic():
            raise OperationError("closed", "session expired")
        session.deadline = time.monotonic() + self.config.lease_s
        if session.process:
            session.process.renew()

    def _operate(self, session, operation, args, call_id, generation):
        identity = operation["operation_id"]
        try:
            if session.closing.is_set() or session.generation != generation:
                raise InterruptedError("operation invalidated before dispatch")
            self._store.update(identity, state="running", call_id=call_id)
            if operation["name"] == "control_prepare":
                if session.process is not None:
                    raise OperationError("conflict", "session was already prepared")
                with self._lock:
                    if any(
                        other.id != session.id
                        and other.robot_id == session.robot_id
                        and other.process is not None
                        and other.process.status()["phase"] not in ("closed", "lost")
                        for other in self._sessions.values()
                    ):
                        raise OperationError(
                            "busy", "robot has another control session"
                        )
                process = self._control_factory(
                    self.config,
                    session.robot_id,
                    session.id,
                    on_event=lambda event: self._feedback_event(session, event),
                    generation=generation,
                )
                session.process = process
                if (
                    session.closing.is_set()
                    or session.deadline <= time.monotonic()
                    or session.generation != generation
                ):
                    process.close()
                    raise InterruptedError("session closed during startup")
                result = process.request(
                    "prepare",
                    {"operation_id": identity, "call_id": call_id},
                    timeout_s=self.config.robots[session.robot_id].operation_timeout_s,
                    generation=generation,
                )
            else:
                if session.closing.is_set() or session.generation != generation:
                    raise InterruptedError("session closed before motion")
                method = (
                    "move" if operation["name"] == "robot_move_joints" else "execute"
                )
                result = session.process.request(
                    method,
                    {**args, "operation_id": identity, "call_id": call_id},
                    timeout_s=self.config.robots[session.robot_id].operation_timeout_s
                    + self.config.rpc_timeout_s * 3,
                    generation=generation,
                )
            self._store.update(
                identity,
                **{
                    **result,
                    "state": "succeeded",
                    "recording_id": session.process.status().get("recording_id"),
                },
            )
        except BaseException as error:
            stop = (
                session.process.status().get("stop_confirmed")
                if session.process
                else None
            )
            if session.process and isinstance(error, (TimeoutError, ConnectionError)):
                try:
                    stop = self._stop(session).get("stop_confirmed")
                except Exception:
                    stop = None
            state = (
                "cancelled"
                if isinstance(error, InterruptedError)
                else "unknown"
                if isinstance(error, ConnectionError)
                else "failed"
            )
            feedback = dict(self._feedback.get(identity, {}))
            if state == "unknown" and feedback.get("submitted") is not True:
                feedback["submitted"] = None
            self._store.update(
                identity,
                **{
                    **feedback,
                    "state": state,
                    "error": str(error),
                    "stop_confirmed": stop,
                },
            )
        finally:
            with session.lock:
                session.active = None
            try:
                self._emit(
                    dict(
                        event="operation.completed",
                        principal=session.principal,
                        session_id=session.id,
                        call_id=call_id,
                        result=self._store.get(identity, session.principal),
                    )
                )
            except Exception:
                session.closing.set()
                if session.process:
                    session.process.close()

    def _feedback_event(self, session, event):
        identity = event.get("operation_id")
        if identity and event.get("event") == "operation.feedback":
            self._feedback[identity] = {
                key: value
                for key, value in event.items()
                if key not in ("event", "operation_id")
            }
        self._emit(
            {
                **event,
                "principal": session.principal,
                "call_id": self._operation_calls.get(identity),
                "session_id": session.id,
            }
        )

    def _stop(self, session, expected_operation=None):
        with session.lock:
            if expected_operation is not None and session.active != expected_operation:
                raise OperationError("conflict", "operation is no longer active")
            session.stopping = True
            session.generation += 1
            generation = session.generation
        try:
            if session.process is None:
                return dict(
                    session_id=session.id,
                    phase="open",
                    stop_confirmed=None,
                    released=True,
                )
            return session.process.request(
                "stop",
                {},
                timeout_s=self.config.rpc_timeout_s * 3 + 1,
                generation=generation,
            )
        finally:
            with session.lock:
                session.stopping = False

    def _close_session(self, session):
        session.closing.set()
        result = (
            session.process.close()
            if session.process
            else dict(
                session_id=session.id,
                phase="closed",
                stop_confirmed=None,
                released=True,
            )
        )
        with self._lock:
            if self._robot_slots.get(session.robot_id) == session.id:
                del self._robot_slots[session.robot_id]
        return result

    def _watch(self):
        while not self._shutdown.wait(0.1):
            failed = self._recording.status()["state"] == "failed"
            for session in list(self._sessions.values()):
                if not session.closing.is_set() and (
                    failed
                    or session.deadline <= time.monotonic()
                    or (
                        session.process is not None
                        and session.process.status()["phase"] in ("lost", "failed")
                    )
                ):
                    session.closing.set()
                    self._pool.submit(self._close_session, session)

    def close(self):
        self._shutdown.set()
        for session in list(self._sessions.values()):
            self._close_session(session)
        self._pool.shutdown(wait=True, cancel_futures=False)
        self._watcher.join(1)
        self._recording.close()
        if self.monitor is not None:
            self.monitor.close()
        self._store.close()

    def snapshot(self, principal):
        snapshot = self.monitor.snapshot(principal) if self.monitor else {}
        sessions = []
        for session in list(self._sessions.values()):
            if session.principal == principal:
                value = {"session_id": session.id, **self._status(session)}
                if session.id in self._observations:
                    value["observation_url"] = (
                        f"/api/monitor/sessions/{session.id}/observation"
                    )
                if value.get("recording_id"):
                    value["artifacts"] = [self._artifact(value["recording_id"])]
                sessions.append(value)
        return {
            **snapshot,
            "sessions": sessions,
            "recording": {
                **self._recording.status(),
                "artifacts": self.artifacts(principal),
            },
        }

    def _artifact(self, identity):
        return {
            **self._recording.artifact(identity),
            "viewer_url": f"#agent-recording/{identity}",
        }

    def artifacts(self, principal):
        identities = self._store.recordings(principal)
        if self.monitor is not None:
            identities.update(self.monitor.recordings(principal))
        identities.update(
            session.process.status().get("recording_id")
            for session in list(self._sessions.values())
            if session.principal == principal and session.process
        )
        if principal == "local" and not self.config.token_files:
            identities.add(self._recording.id)
        return [self._artifact(identity) for identity in identities if identity]

    def observation(self, identity, principal, *, camera=None):
        self._session(identity, principal, closed=True)
        value = self._observations.get(identity)
        if value is None:
            raise KeyError("no observation has been requested")
        if camera is not None:
            return next(image for image in value["images"] if image["camera"] == camera)
        return {
            **value,
            "images": [
                {key: item for key, item in image.items() if key != "data"}
                for image in value["images"]
            ],
        }

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

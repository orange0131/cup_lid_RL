"""Independent control process with a lease and an out-of-band stop path."""

from concurrent.futures import Future
import multiprocessing
import pickle
import queue
import select
import socket
import threading
import time
import uuid


def _serve(
    config,
    robot_id,
    session_id,
    incoming,
    safety,
    outgoing,
    initial_generation,
    adapter_factory,
):
    from .recording import EventRecorder
    from .robots import connect
    from ..integrations.model import stage_model

    recorder = adapter = None
    cancelled = threading.Event()
    lease = float("inf")
    closing = False
    generation = initial_generation
    output_failed = threading.Event()
    active = reader = None
    send_lock = threading.Lock()
    state = dict(
        session_id=session_id,
        robot_id=robot_id,
        phase="opening",
        prepared=False,
        stop_confirmed=None,
        released=False,
    )

    def send(value):
        with send_lock:
            try:
                outgoing.put_nowait(value)
            except queue.Full:
                cancelled.set()
                output_failed.set()

    def update(**values):
        state.update(values)
        send({"status": dict(state)})

    def event(data):
        recorder.submit(data)
        send({"event": data})

    def work(identity, method, arguments):
        try:
            if method == "prepare":
                update(phase="preparing")
                value = adapter.prepare()
                metadata = adapter.record_metadata()
                metadata["model"] = stage_model(
                    metadata["model"], directory=recorder.run.dir
                )
                event(
                    {
                        **metadata,
                        "operation_id": arguments.get("operation_id"),
                        "call_id": arguments.get("call_id"),
                    }
                )
                if cancelled.is_set():
                    raise InterruptedError("preparation cancelled")
                update(phase="ready", prepared=True)
            elif method in ("move", "execute"):
                if method == "move":
                    plan = adapter.plan(
                        arguments["group"], arguments["targets"], require_backend=False
                    )
                    plan_id = plan["plan_id"]
                else:
                    plan_id = arguments["plan_id"]
                value = adapter.execute(
                    plan_id,
                    cancelled,
                    lambda feedback: event(
                        {
                            "event": "operation.feedback",
                            "operation_id": arguments["operation_id"],
                            "call_id": arguments.get("call_id"),
                            **feedback,
                        }
                    ),
                )
                update(
                    phase="ready",
                    stop_confirmed=value.get("stop_confirmed"),
                    stop_evidence=value.get("stop_evidence"),
                )
            else:
                value = getattr(adapter, method)(**arguments)
            send({"id": identity, "result": value})
        except BaseException as error:
            if method in ("prepare", "move", "execute"):
                cancelled.set()
                try:
                    evidence = adapter.stop()
                    update(
                        phase="ready"
                        if state["prepared"] and evidence.get("stop_confirmed") is True
                        else "faulted",
                        **evidence,
                    )
                except Exception as stop_error:
                    update(
                        phase="faulted",
                        stop_confirmed=False,
                        stop_error=str(stop_error),
                    )
            send(
                {
                    "id": identity,
                    "error": {"type": type(error).__name__, "message": str(error)},
                }
            )

    def stop(close=False):
        nonlocal closing
        cancelled.set()
        if close:
            closing = True
        update(phase="closing" if close else "stopping")
        confirmed = None
        error = None
        evidence = {}
        if adapter is not None and (state["prepared"] or active is not None):
            try:
                evidence = adapter.stop()
                if active is not None and active.is_alive():
                    active.join(config.rpc_timeout_s + 0.5)
                    if active.is_alive():
                        raise TimeoutError(
                            "active operation did not quiesce after stop"
                        )
                    evidence = adapter.stop()
                confirmed = evidence["stop_confirmed"]
            except Exception as failure:
                confirmed, error = False, str(failure)
        update(
            phase="closing"
            if close
            else "ready"
            if confirmed and state["prepared"]
            else "open"
            if not state["prepared"] and active is None
            else "faulted",
            stop_confirmed=confirmed,
            stop_error=error,
            stop_evidence=evidence.get("stop_evidence") if confirmed else None,
        )
        return dict(state)

    try:
        recorder = EventRecorder(config.root, "control-" + session_id)
        adapter = (adapter_factory or connect)(
            config,
            robot_id,
            on_observation=lambda observation: recorder.submit(
                {
                    "event": "robot.observation",
                    "observation": observation,
                    "session_id": session_id,
                }
            ),
        )
        update(phase="open", recording_id=recorder.id)
        lease = time.monotonic() + config.lease_s
        while not closing:
            if (
                time.monotonic() >= lease
                or recorder.status()["state"] == "failed"
                or output_failed.is_set()
            ):
                update(
                    reason="lease expired"
                    if time.monotonic() >= lease
                    else "recording failed"
                )
                stop(close=True)
                break
            readable, _, _ = select.select([safety, incoming], [], [], 0.05)
            if not readable:
                continue
            try:
                packet = readable[0].recv(65536)
                if not packet:
                    raise EOFError
                message = pickle.loads(packet)
            except (EOFError, ConnectionError):
                update(reason="control service lost")
                stop(close=True)
                break
            identity, method, args = message["id"], message["method"], message["args"]
            if method == "renew":
                lease = time.monotonic() + config.lease_s
                continue
            if method in ("stop", "close"):
                generation = max(generation, message.get("generation", 0))
                result = stop(close=method == "close")
                send({"id": identity, "result": result})
                continue
            if message.get("generation", 0) != generation and method in (
                "prepare",
                "move",
                "execute",
            ):
                send(
                    {
                        "id": identity,
                        "error": {
                            "type": "InterruptedError",
                            "message": "operation invalidated by stop",
                        },
                    }
                )
                continue
            motion = method in ("prepare", "move", "execute")
            lane = active if motion else reader
            invalid = closing or (lane is not None and lane.is_alive())
            if method != "prepare" and state["phase"] not in ("ready", "moving"):
                invalid = True
            if motion and method != "prepare" and state["phase"] != "ready":
                invalid = True
            if method == "prepare" and state["phase"] != "open":
                invalid = True
            if invalid:
                send(
                    {
                        "id": identity,
                        "error": {
                            "type": "RuntimeError",
                            "message": "control state is not ready or operation is busy",
                        },
                    }
                )
                continue
            if motion:
                cancelled.clear()
                if method != "prepare":
                    update(phase="moving", stop_confirmed=None, stop_evidence=None)
            thread = threading.Thread(
                target=work, args=(identity, method, args), daemon=True
            )
            if motion:
                active = thread
            else:
                reader = thread
            thread.start()
    except BaseException as error:
        state.update(error=str(error), phase="failed")
        try:
            stop(close=True)
        except Exception:
            pass
    finally:
        if adapter is not None:
            try:
                if reader is not None:
                    reader.join(config.rpc_timeout_s + 0.5)
                    if reader.is_alive():
                        raise TimeoutError("observation or computation has not exited")
                adapter.close()
                state["released"] = True
            except Exception as error:
                state["cleanup_error"] = str(error)
        if recorder is not None:
            state["recording"] = recorder.close()
        state["phase"] = "closed"
        try:
            send({"status": dict(state)})
            send({"finished": True})
        except Exception:
            pass
        incoming.close()
        safety.close()
        outgoing.close()
        flushed = threading.Thread(target=outgoing.join_thread, daemon=True)
        flushed.start()
        flushed.join(0.5)
        if flushed.is_alive():
            outgoing.cancel_join_thread()


class ControlProcess:
    def __init__(
        self,
        config,
        robot_id,
        session_id,
        *,
        on_event=lambda event: None,
        generation=0,
        adapter_factory=None,
    ):
        self.config = config
        self._lock = threading.Lock()
        self._pending = {}
        self._state = dict(
            session_id=session_id,
            robot_id=robot_id,
            phase="opening",
            stop_confirmed=None,
            released=False,
        )
        self._on_event = on_event
        context = multiprocessing.get_context("spawn")
        child, self._commands = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        safety_child, self._safety = socket.socketpair(
            socket.AF_UNIX, socket.SOCK_SEQPACKET
        )
        self._commands.setblocking(False)
        self._safety.setblocking(False)
        self._events = context.Queue(256)
        self._process = context.Process(
            target=_serve,
            args=(
                config,
                robot_id,
                session_id,
                child,
                safety_child,
                self._events,
                generation,
                adapter_factory,
            ),
            name="control-" + session_id,
        )
        self._process.start()
        child.close()
        safety_child.close()
        self._listener = threading.Thread(target=self._receive, daemon=True)
        self._listener.start()

    def _receive(self):
        try:
            while True:
                try:
                    value = self._events.get(timeout=0.1)
                except queue.Empty:
                    if not self._process.is_alive():
                        break
                    continue
                if "status" in value:
                    self._state = value["status"]
                elif "event" in value:
                    self._on_event(value["event"])
                elif "finished" in value:
                    return
                else:
                    with self._lock:
                        future = self._pending.pop(value["id"], None)
                    if future is not None:
                        if "error" in value:
                            error = value["error"]
                            kind = {
                                "ValueError": ValueError,
                                "TimeoutError": TimeoutError,
                                "InterruptedError": InterruptedError,
                            }.get(error["type"], RuntimeError)
                            future.set_exception(kind(error["message"]))
                        else:
                            future.set_result(value["result"])
        except BaseException as error:
            self._state.update(error=str(error))
        finally:
            if self._state["phase"] != "closed":
                self._state.update(phase="lost", stop_confirmed=None, released=False)
                self._commands.close()
                self._safety.close()
            with self._lock:
                pending, self._pending = self._pending, {}
            for future in pending.values():
                future.set_exception(
                    ConnectionError("control process lost; outcome unknown")
                )

    def request(self, method, args, *, timeout_s=None, generation=0):
        identity = uuid.uuid4().hex
        future = Future()
        with self._lock:
            self._pending[identity] = future
            try:
                channel = (
                    self._safety if method in ("stop", "close") else self._commands
                )
                packet = pickle.dumps(
                    dict(id=identity, method=method, args=args, generation=generation)
                )
                if len(packet) > 65536:
                    raise ValueError("control request exceeds 64 KiB")
                channel.send(packet)
            except Exception:
                self._pending.pop(identity, None)
                raise
        try:
            return future.result(timeout=timeout_s or self.config.rpc_timeout_s * 3)
        finally:
            with self._lock:
                self._pending.pop(identity, None)

    def renew(self):
        with self._lock:
            self._commands.send(pickle.dumps(dict(id=None, method="renew", args={})))

    def status(self):
        return dict(self._state)

    def close(self):
        if self._process.is_alive():
            try:
                self.request("close", {}, timeout_s=self.config.shutdown_timeout_s)
            except Exception as error:
                self._state.update(cleanup_error=str(error))
            self._commands.close()
            self._safety.close()
            self._process.join(self.config.shutdown_timeout_s)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(1)
                self._state.update(phase="lost", stop_confirmed=None, released=False)
        self._listener.join(1)
        return self.status()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

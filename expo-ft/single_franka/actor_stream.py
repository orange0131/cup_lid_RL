"""Single-flight inference and latest observations on a bounded duplex connection."""

from concurrent.futures import Future
import logging
from queue import Queue
import socket
import threading
import time

import numpy as np
from openpi_client import msgpack_numpy
from websockets.extensions.permessage_deflate import ServerPerMessageDeflateFactory
from websockets.sync.server import serve


class ActorStream:
    def __init__(self, policy, contract, epoch, *, port=0, on_timing=None):
        self.policy, self.contract, self.epoch = policy, contract, epoch
        self.on_timing = on_timing or (lambda _: None)
        self.lock = threading.RLock()
        self.connection = self.latest = self.inflight = None
        self.editor_image_age_s = None
        self.jobs = Queue(maxsize=1)
        self.worker = threading.Thread(target=self._work, name="expo-gpu", daemon=True)
        self.worker.start()
        self.server = serve(
            self._connection,
            "127.0.0.1",
            port,
            compression=None,
            extensions=[ServerPerMessageDeflateFactory(compress_settings={"level": 1})],
            max_size=2**21,
            close_timeout=1,
        )
        self.port = self.server.socket.getsockname()[1]
        self.listener = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.listener.start()

    def _work(self):
        while (job := self.jobs.get()) is not None:
            function, future = job
            try:
                future.set_result(function())
            except BaseException as error:
                future.set_exception(error)
            finally:
                self.jobs.task_done()

    def execute(self, function):
        with self.lock:
            if self.connection is not None:
                raise RuntimeError("policy operation requested during a stream episode")
        future = Future()
        self.jobs.put((function, future), timeout=5)
        return future.result(timeout=600)

    def latest_observation(self):
        with self.lock:
            if self.latest is None:
                raise RuntimeError("no live editor observation on inference stream")
            self.editor_image_age_s = max(
                0.0,
                self.latest["source_state_time_s"] - self.latest["image_source_time_s"],
            )
            if self.editor_image_age_s > 0.5:
                raise TimeoutError("latest stream images are stale")
            return self.latest["observation"], self.latest["source_state_time_s"]

    def _snapshot(self, message, *, state_only=False):
        observation, stamp = message["observation"], message["source_state_time_s"]
        image_stamp = message.get("source_image_time_s", stamp)
        if (
            not isinstance(image_stamp, (int, float))
            or not np.isfinite(image_stamp)
            or image_stamp <= 0
        ):
            raise ValueError("invalid stream image timestamp")
        if state_only:
            if not set(observation) <= {"observation/state", "prompt"}:
                raise ValueError("state refresh cannot replace images")
            with self.lock:
                if self.latest is None:
                    raise ValueError("state refresh requires an image snapshot")
                observation = {**self.latest["observation"], **observation}
                image_stamp = self.latest["image_source_time_s"]
        if not isinstance(stamp, (int, float)) or not np.isfinite(stamp) or stamp <= 0:
            raise ValueError("invalid stream observation timestamp")
        state = np.asarray(observation["observation/state"])
        if state.shape != (58,) or not np.isfinite(state).all():
            raise ValueError("stream requires finite 58D measured state")
        for key in ("observation/image", "observation/wrist_image"):
            value = observation[key]
            if value.shape != (224, 224, 3) or value.dtype != np.uint8:
                raise ValueError("stream requires original 224x224 uint8 RGB")
        with self.lock:
            if self.latest is None or stamp >= self.latest["source_state_time_s"]:
                self.latest = dict(
                    observation=observation,
                    source_state_time_s=stamp,
                    image_source_time_s=image_stamp,
                )

    def _infer(self, connection, epoch, request, queued_at):
        try:
            with self.lock:
                if self.connection is not connection:
                    return
            started = time.monotonic()
            self.editor_image_age_s = None
            actions = self.policy(
                request["observation"], rtc_context=request["rtc_context"]
            )
            info = self.policy.last_rtc_info
            with self.lock:
                if self.connection is not connection:
                    return
                if self.epoch() != epoch:
                    raise ValueError("inference epoch changed before reply")
            timing = dict(
                server_queue_s=started - queued_at,
                server_inference_s=time.monotonic() - started,
                editor_image_age_s=self.editor_image_age_s,
                **info.get("timing", {}),
            )
            self.on_timing(dict(request_id=request["request_id"], **timing))
            with self.lock:
                self.inflight = None
            connection.send(
                msgpack_numpy.packb(
                    dict(
                        kind="result",
                        epoch=epoch,
                        request_id=request["request_id"],
                        actions=actions,
                        rtc_guidance=info,
                        timing=timing,
                    )
                )
            )
        except BaseException as error:
            with self.lock:
                if self.connection is not connection:
                    return
            logging.exception("Duplex actor inference failed")
            try:
                connection.send(
                    msgpack_numpy.packb(dict(kind="error", message=str(error)))
                )
            finally:
                connection.close()

    def _connection(self, connection):
        try:
            connection.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            hello = msgpack_numpy.unpackb(connection.recv(timeout=10))
            codec = hello.get("image_codec", "rgb-array-v1")
            if codec not in ("rgb-array-v1", "xor-zlib-v1"):
                raise ValueError("unsupported inference image codec")
            decoder = None
            if codec == "xor-zlib-v1":
                from single_franka.stream_images import StreamImages

                decoder = StreamImages()
                hello["observation"] = decoder.decode(hello["observation"])
            epoch = self.epoch()
            if (
                hello.get("kind") != "hello"
                or hello.get("protocol") != 1
                or hello.get("contract") != self.contract
                or hello.get("epoch") != epoch
                or not epoch.get("episode_id")
            ):
                raise ValueError(
                    "inference stream contract, episode or policy mismatch"
                )
            with self.lock:
                if self.connection is not None:
                    raise RuntimeError("inference stream already has an active client")
                self.connection, self.latest, self.inflight = connection, None, None
            self._snapshot(hello)
            prime = Future()
            self.jobs.put(
                (
                    lambda: self.policy(
                        hello["observation"],
                        rtc_context=dict(
                            protocol=1,
                            has_previous=False,
                            source_state_time_s=hello["source_state_time_s"],
                        ),
                    ),
                    prime,
                ),
                timeout=5,
            )
            prime.result(timeout=60)
            connection.send(
                msgpack_numpy.packb(
                    dict(kind="ready", protocol=1, epoch=epoch, image_codec=codec)
                )
            )
            seen = set()
            for raw in connection:
                message = msgpack_numpy.unpackb(raw)
                if message.get("epoch") != epoch or self.epoch() != epoch:
                    raise ValueError("inference stream epoch changed")
                if message.get("kind") == "observation":
                    if decoder is not None:
                        message["observation"] = decoder.decode(message["observation"])
                    self._snapshot(message)
                elif message.get("kind") == "state":
                    self._snapshot(message, state_only=True)
                elif message.get("kind") == "infer":
                    request = message["request"]
                    if decoder is not None:
                        request["observation"] = decoder.decode(request["observation"])
                    request_id = request["request_id"]
                    with self.lock:
                        if (
                            self.inflight is not None
                            or request_id in seen
                            or len(seen) >= 8192
                        ):
                            raise RuntimeError(
                                "duplicate or concurrent stream inference"
                            )
                        self.inflight = request_id
                    seen.add(request_id)
                    self._snapshot(
                        dict(
                            observation=request["observation"],
                            source_state_time_s=request["rtc_context"][
                                "source_state_time_s"
                            ],
                            source_image_time_s=request["rtc_context"].get(
                                "source_image_time_s",
                                request["rtc_context"]["source_state_time_s"],
                            ),
                        )
                    )
                    queued_at = time.monotonic()
                    future = Future()
                    self.jobs.put_nowait(
                        (
                            lambda request=request, queued_at=queued_at: self._infer(
                                connection, epoch, request, queued_at
                            ),
                            future,
                        )
                    )
                else:
                    raise ValueError("unsupported inference stream message")
        except BaseException as error:
            try:
                connection.send(
                    msgpack_numpy.packb(dict(kind="error", message=str(error)))
                )
            except Exception:
                pass
        finally:
            with self.lock:
                if self.connection is connection:
                    self.connection, self.latest, self.inflight = None, None, None
            connection.close()

    def close(self):
        with self.lock:
            connection = self.connection
        if connection is not None:
            connection.close()
        self.server.shutdown()
        self.jobs.put(None, timeout=5)
        self.worker.join(timeout=10)
        self.listener.join(timeout=2)
        if self.worker.is_alive():
            raise RuntimeError("inference GPU worker did not stop")

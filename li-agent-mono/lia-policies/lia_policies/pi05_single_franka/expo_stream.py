"""Duplex EXPO inference with one request and a latest-observation slot."""

import socket
import threading
import time

from websockets.extensions.permessage_deflate import ClientPerMessageDeflateFactory
from websockets.sync.client import connect

from .transport import packb, unpackb


class ExpoStream:
    def __init__(
        self,
        uri,
        mailbox,
        contract,
        epoch,
        observation,
        *,
        log=None,
        image_encoder=None,
    ):
        self.mailbox, self.epoch, self.observation = mailbox, dict(epoch), observation
        self.log = log or (lambda _: None)
        self.image_encoder = image_encoder
        self.image_codec = (
            image_encoder.name if image_encoder is not None else "rgb-array-v1"
        )
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.flight = None
        self.reader = self.writer = None
        self.socket = connect(
            uri,
            compression=None,
            extensions=[ClientPerMessageDeflateFactory(compress_settings={"level": 1})],
            max_size=2**21,
            open_timeout=10,
            close_timeout=1,
        )
        try:
            self.socket.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.socket.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
            self.socket.send(
                packb(
                    dict(
                        kind="hello",
                        protocol=1,
                        contract=contract,
                        epoch=self.epoch,
                        image_codec=self.image_codec,
                        **self._snapshot(observation()),
                    )
                )
            )
            ready = unpackb(self.socket.recv(timeout=10))
            if ready != dict(
                kind="ready", protocol=1, epoch=self.epoch, image_codec=self.image_codec
            ):
                raise ValueError("inference stream handshake rejected: " + str(ready))
            self.reader = threading.Thread(
                target=self._read, name="expo-stream-recv", daemon=True
            )
            self.writer = threading.Thread(
                target=self._write, name="expo-stream-send", daemon=True
            )
            self.reader.start()
            self.writer.start()
        except BaseException:
            self.close()
            raise

    def _snapshot(self, value):
        if self.image_encoder is None:
            return value
        return {**value, "observation": self.image_encoder.encode(value["observation"])}

    def _fail(self, error):
        if not self.cancel.is_set():
            self.cancel.set()
            self.mailbox.fail(error)
            self.socket.close()

    def _write(self):
        sent, refresh_at, image_at = None, 0.0, -float("inf")
        try:
            while not self.cancel.is_set() and not self.mailbox.closed:
                pending = self.mailbox.poll()
                with self.lock:
                    flight = self.flight
                if pending is not None and pending["request_id"] != sent:
                    if flight is not None:
                        raise RuntimeError("two EXPO stream requests in flight")
                    sent = pending["request_id"]
                    started = time.monotonic()
                    with self.lock:
                        self.flight = sent, started
                    request = pending
                    if self.image_encoder is not None:
                        request = {
                            **pending,
                            "observation": self.image_encoder.encode(
                                pending["observation"]
                            ),
                        }
                    self.socket.send(
                        packb(dict(kind="infer", epoch=self.epoch, request=request))
                    )
                    refresh_at = time.monotonic() + 0.05
                    image_at = -float("inf")
                elif flight is not None and time.monotonic() >= refresh_at:
                    snapshot = self.observation()
                    full = time.monotonic() - image_at >= 0.15
                    if not full:
                        snapshot["observation"] = {
                            key: value
                            for key, value in snapshot["observation"].items()
                            if key in ("observation/state", "prompt")
                        }
                    else:
                        snapshot = self._snapshot(snapshot)
                    self.socket.send(
                        packb(
                            dict(
                                kind="observation" if full else "state",
                                epoch=self.epoch,
                                **snapshot,
                            )
                        )
                    )
                    if full:
                        image_at = time.monotonic()
                    refresh_at = time.monotonic() + 0.05
                else:
                    with self.mailbox.condition:
                        self.mailbox.condition.wait(timeout=0.005)
        except BaseException as error:
            self._fail(error)

    def _read(self):
        try:
            for raw in self.socket:
                response = unpackb(raw)
                if response.get("kind") == "error":
                    raise RuntimeError("remote inference: " + response["message"])
                with self.lock:
                    flight = self.flight
                    if (
                        response.get("kind") != "result"
                        or response.get("epoch") != self.epoch
                        or flight is None
                        or response.get("request_id") != flight[0]
                    ):
                        raise ValueError("unexpected inference stream response")
                    self.flight = None
                self.mailbox.deliver(
                    response["request_id"],
                    response["actions"],
                    response["rtc_guidance"],
                )
                self.log(
                    dict(
                        event="expo_stream_timing",
                        request_id=flight[0],
                        client_round_trip_s=time.monotonic() - flight[1],
                        **response.get("timing", {}),
                    )
                )
            if not self.cancel.is_set():
                raise RuntimeError("inference stream disconnected during episode")
        except BaseException as error:
            self._fail(error)

    def close(self):
        self.cancel.set()
        self.mailbox.close()
        if getattr(self, "socket", None) is not None:
            self.socket.close()
        for thread in (self.reader, self.writer):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=2)
                if thread.is_alive():
                    raise RuntimeError("EXPO stream thread did not stop")
        if self.image_encoder is not None:
            self.image_encoder.close()

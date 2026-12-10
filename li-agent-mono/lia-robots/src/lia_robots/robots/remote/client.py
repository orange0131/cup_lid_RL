from concurrent.futures import Future, TimeoutError as FutureTimeout
from types import MappingProxyType
import threading

from inspect_robots.types import Observation, StepResult

from ...rpc.codec import VERSION, pack, unpack
from ...rpc.image_codec import (
    EncodedImage,
    ImageDecoder,
    transport_options,
)
from ...rpc.image_negotiation import (
    DISCOVER,
    select_options,
    validate_capabilities,
    confirmed_encoder,
)
from ...rpc.errors import raise_error
from ...rpc.transport import dial, positive


class RemoteClock:
    def __init__(self, body, clock_id):
        self._body, self.id = body, clock_id

    def now_ns(self):
        return self._body._call("now_ns")

    def wait_until(self, time_ns, *, timeout_s):
        positive(timeout_s, "timeout_s")
        return self._body._call(
            "wait_until",
            {"time_ns": time_ns, "timeout_s": timeout_s},
            timeout_s=timeout_s + self._body._timeout_s,
        )


class RemoteEmbodiment:
    """An Inspect-compatible control session. Closing it leaves the hosted embodiment alive."""

    def __init__(
        self,
        endpoint,
        *,
        robot_id,
        timeout_s=30.0,
        heartbeat_s=1.0,
        ssl_context=None,
        token=None,
        image_transport="raw",
        image_compression_level=1,
        image_keyframe_interval=60,
        image_quality=23,
        image_options=None,
    ):
        options = transport_options(
            image_transport,
            image_compression_level,
            image_keyframe_interval,
            image_quality,
            options=image_options,
        )
        self.image_transport = options["codec"]
        self.image_encoder = None
        self.image_capabilities = None
        self._decoder = None
        self._timeout_s = positive(timeout_s, "timeout_s")
        self._lock = threading.Lock()
        self._pending = {}
        self._next_id = 0
        self._closed = False
        self._clock = None
        self._connection = dial(
            endpoint,
            timeout_s=timeout_s,
            heartbeat_s=heartbeat_s,
            ssl_context=ssl_context,
            token=token,
        )
        try:
            hello = {"version": VERSION, "robot_id": robot_id}
            if image_transport != "raw":
                self.image_capabilities = _image_capabilities(
                    self._connection, robot_id, timeout_s
                )
                select_options(options, self.image_capabilities)
                hello = {"image_transport": options}
            self._connection.send(pack(hello))
            description = unpack(self._connection.recv(timeout=timeout_s))
            if description["version"] != VERSION or description["robot_id"] != robot_id:
                raise ValueError("remote identity or protocol mismatch")
            if (
                image_transport != "raw"
                and description.get("image_transport") != options
            ):
                raise ValueError("image transport negotiation mismatch")
            if image_transport == "raw" and "image_transport" in description:
                raise ValueError("unexpected image transport negotiation")
            self.info, self.model = description["info"], description["model"]
            if image_transport != "raw":
                self.image_encoder = confirmed_encoder(
                    options, description, self.image_capabilities
                )
                self._decoder = ImageDecoder(
                    self.info.observation_space.cameras,
                    codec=image_transport,
                    options=options,
                )
            self.native_streams = MappingProxyType(description["native_streams"])
            self.command_inputs = MappingProxyType(description["command_inputs"])
            self.hold_tolerances = MappingProxyType(
                description.get("hold_tolerances", {})
            )
        except BaseException:
            self._connection.close()
            if self._decoder is not None:
                self._decoder.close()
            raise
        self._reader = threading.Thread(
            target=self._receive, daemon=True, name="remote-replies"
        )
        self._reader.start()

    @property
    def clock(self):
        if self._clock is None or self._closed:
            raise RuntimeError("clock is available from reset until close")
        return self._clock

    def reset(self, scene, *, seed=None):
        observation = self._call("reset", {"scene": scene, "seed": seed})
        self._clock = RemoteClock(self, self._call("clock_id"))
        return observation

    def step(self, action):
        return self._call("step", {"action": action})

    def get_observation(self) -> Observation:
        return self._call("get_observation")

    def route(self, source):
        return self._call("route", {"source": source})

    def stop(self):
        return self._call("stop")

    def _call(self, method, args=None, *, timeout_s=None):
        with self._lock:
            if self._closed:
                raise ConnectionError("remote embodiment connection is closed")
            request_id = self._next_id
            self._next_id += 1
            future = Future()
            self._pending[request_id] = future
        try:
            payload = pack({"id": request_id, "method": method, "args": args or {}})
        except Exception:
            with self._lock:
                self._pending.pop(request_id, None)
            raise
        try:
            self._connection.send(payload)
            response = future.result(timeout=timeout_s or self._timeout_s)
        except FutureTimeout:
            self._disconnect()
            raise TimeoutError(
                f"remote {method} timed out; session closed, outcome is unknown"
            ) from None
        except Exception:
            self._disconnect()
            raise
        if "error" in response:
            raise_error(response["error"])
        return response["result"]

    def _receive(self):
        failure = "remote connection lost"
        try:
            for message in self._connection:
                response = unpack(message)
                if (
                    not isinstance(response, dict)
                    or type(response.get("id")) is not int
                    or set(response) not in ({"id", "result"}, {"id", "error"})
                ):
                    raise ValueError("invalid remote response")
                if "error" in response and (
                    not isinstance(response["error"], dict)
                    or set(response["error"]) != {"type", "message"}
                    or not all(
                        isinstance(value, str) for value in response["error"].values()
                    )
                ):
                    raise ValueError("invalid remote error")
                if "result" in response:
                    if self._decoder is not None:
                        response["result"] = self._decoder.decode(response["result"])
                    else:
                        value = response["result"]
                        observation = (
                            value.observation
                            if isinstance(value, StepResult)
                            else value
                        )
                        if isinstance(observation, Observation) and any(
                            isinstance(image, EncodedImage)
                            for image in observation.images.values()
                        ):
                            raise ValueError("encoded image without negotiation")
                with self._lock:
                    future = self._pending.pop(response["id"], None)
                if future is None:
                    raise ValueError("unexpected remote response")
                future.set_result(response)
        except Exception as error:
            failure = f"remote reply failed: {error}"
        finally:
            self._connection.close()
            if self._decoder is not None:
                self._decoder.close()
            with self._lock:
                self._closed = True
                pending, self._pending = self._pending, {}
            for future in pending.values():
                future.set_exception(
                    ConnectionError(
                        f"{failure}; reconnect and reset before controlling"
                    )
                )

    def _disconnect(self):
        with self._lock:
            self._closed = True
        self._connection.close()

    def close(self):
        with self._lock:
            if self._closed:
                return
        try:
            self._call("close")
        finally:
            self._disconnect()
            self._reader.join(timeout=2)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def connect(endpoint, *, robot_id, **options) -> RemoteEmbodiment:
    return RemoteEmbodiment(endpoint, robot_id=robot_id, **options)


def _image_capabilities(connection, robot_id, timeout_s):
    connection.send(
        pack({"version": VERSION, "robot_id": robot_id, "image_transport": DISCOVER})
    )
    response = unpack(connection.recv(timeout=timeout_s))
    if (
        not isinstance(response, dict)
        or set(response) != {"version", "robot_id", "image_capabilities"}
        or response["version"] != VERSION
        or response["robot_id"] != robot_id
    ):
        raise ValueError("image capability negotiation mismatch")
    return validate_capabilities(response["image_capabilities"])


def get_image_capabilities(
    endpoint, *, robot_id, timeout_s=30.0, heartbeat_s=1.0, ssl_context=None, token=None
):
    """Discover permitted transports without acquiring control or reading devices."""
    with dial(
        endpoint,
        timeout_s=timeout_s,
        heartbeat_s=heartbeat_s,
        ssl_context=ssl_context,
        token=token,
    ) as connection:
        return _image_capabilities(connection, robot_id, timeout_s)

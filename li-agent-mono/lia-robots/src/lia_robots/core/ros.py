"""ROS 2 for Lia embodiments: a private rclpy node, its clock, native stream subscriptions and the Image codec."""

from __future__ import annotations

from collections.abc import Callable
import sys
import threading
import time
from typing import Any

import numpy as np

from .embodiment import NativeStream

_ENCODINGS = {
    "rgb8": (np.uint8, 3),
    "bgr8": (np.uint8, 3),
    "rgba8": (np.uint8, 4),
    "bgra8": (np.uint8, 4),
    "mono8": (np.uint8, 1),
    "mono16": (np.uint16, 1),
    "16UC1": (np.uint16, 1),
    "32FC1": (np.float32, 1),
}


class RosClock:
    """A Clock over an rclpy clock; backward jumps and ROS time activation end a wait."""

    _POLL_S = 0.005

    def __init__(self, clock, id: str):
        from rclpy.clock import JumpThreshold
        from rclpy.duration import Duration

        self.id = id
        self._clock = clock
        self._condition = threading.Condition()
        self._jumps = 0
        self._jump_handle = clock.create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1)),
            post_callback=self._jumped,
        )

    def _jumped(self, _jump):
        with self._condition:
            self._jumps += 1
            self._condition.notify_all()

    def now_ns(self) -> int:
        return self._clock.now().nanoseconds

    def wait_until(self, time_ns: int, *, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        with self._condition:
            jumps = self._jumps
            while (now := self.now_ns()) < time_ns:
                if self._jumps != jumps:
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"{self.id} clock did not reach {time_ns} ns within {timeout_s} s"
                    )
                self._condition.wait(
                    min(remaining, (time_ns - now) / 1e9, self._POLL_S)
                )
            return True


class Ros:
    """A private rclpy context with one node, spun on its own thread until `close()`."""

    def __init__(self, name: str, *, use_sim_time: bool = False):
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter

        self._context = rclpy.Context()
        rclpy.init(context=self._context)
        try:
            self.node = Node(
                name,
                context=self._context,
                parameter_overrides=[Parameter("use_sim_time", value=use_sim_time)],
            )
            self._executor = MultiThreadedExecutor(context=self._context)
            self._executor.add_node(self.node)
        except BaseException:
            self._context.try_shutdown()
            raise
        self.clock = RosClock(
            self.node.get_clock(), "ros_sim" if use_sim_time else "ros"
        )
        self._thread = threading.Thread(
            target=self._executor.spin, name=f"ros-{name}", daemon=True
        )
        self._thread.start()

    def subscribe(self, stream: NativeStream, callback: Callable[[Any], None]):
        """Deliver each raw message to `callback` on the executor thread.

        Best-effort delivery matches reliable and best-effort publishers alike; a slow callback drops samples.
        """
        if stream.protocol != "ros2":
            raise ValueError(
                f"cannot subscribe to a {stream.protocol} stream over ROS 2"
            )
        from rclpy.qos import qos_profile_sensor_data
        from rosidl_runtime_py.utilities import get_message

        return self.node.create_subscription(
            get_message(stream.message_type),
            stream.address,
            callback,
            qos_profile_sensor_data,
        )

    def close(self):
        from rclpy.action import ActionClient, ActionServer

        self._executor.shutdown()
        self._thread.join()
        # destroy_node() leaves actions alive, holding handles into the destroyed node.
        for waitable in list(self.node.waitables):
            if isinstance(waitable, (ActionClient, ActionServer)):
                waitable.destroy()
        self.node.destroy_node()
        self._context.try_shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def image_array(message) -> np.ndarray:
    """A (height, width, channels) view of a sensor_msgs Image's pixels, in its own encoding."""
    if message.encoding not in _ENCODINGS:
        raise ValueError(f"unsupported image encoding {message.encoding!r}")
    dtype, channels = _ENCODINGS[message.encoding]
    dtype = np.dtype(dtype).newbyteorder(">" if message.is_bigendian else "<")
    row = message.width * channels * dtype.itemsize
    if message.step < row or len(message.data) != message.step * message.height:
        raise ValueError("image step or data length disagrees with its size")
    rows = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)[
        :, :row
    ]
    return rows.view(dtype).reshape(message.height, message.width, channels)


def image_message(image: np.ndarray, *, encoding: str, stamp_ns: int, frame: str):
    """A sensor_msgs Image of a (height, width[, channels]) array already in `encoding`."""
    from sensor_msgs.msg import Image

    if encoding not in _ENCODINGS:
        raise ValueError(f"unsupported image encoding {encoding!r}")
    dtype, channels = _ENCODINGS[encoding]
    if (
        image.dtype != dtype
        or image.ndim not in (2, 3)
        or image.size != image.shape[0] * image.shape[1] * channels
    ):
        raise ValueError(
            f"{encoding} needs a {np.dtype(dtype)} array of shape (height, width, {channels})"
        )
    message = Image(
        height=image.shape[0],
        width=image.shape[1],
        encoding=encoding,
        is_bigendian=sys.byteorder == "big",
        step=image.shape[1] * channels * image.itemsize,
        data=np.ascontiguousarray(image).tobytes(),
    )
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(
        stamp_ns, 1_000_000_000
    )
    message.header.frame_id = frame
    return message

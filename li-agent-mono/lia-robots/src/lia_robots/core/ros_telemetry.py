"""Puts an embodiment on the ROS graph: its model as robot_description, and the streams it publishes itself."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from .embodiment import Model, NativeStream
from .ros import Ros


class Telemetry:
    """Embodiments whose devices are not on ROS, such as SDK drivers or simulators, publish natively through this."""

    def __init__(self, ros: Ros, model: Model, *, namespace: str = ""):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String

        self._node = ros.node
        self._namespace = namespace.rstrip("/")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._description = self._node.create_publisher(
            String, f"{self._namespace}/robot_description", latched
        )
        self._description.publish(String(data=model.urdf))
        self._publishers: dict[str, Any] = {}
        self._streams: dict[str, NativeStream] = {}

    @property
    def native_streams(self) -> Mapping[str, NativeStream]:
        return MappingProxyType(self._streams)

    def advertise(self, name: str, message_type: str) -> NativeStream:
        from rosidl_runtime_py.utilities import get_message

        if name in self._streams:
            raise ValueError(f"stream {name} is already advertised")
        stream = NativeStream("ros2", f"{self._namespace}/{name}", message_type)
        self._publishers[name] = self._node.create_publisher(
            get_message(message_type), stream.address, 10
        )
        self._streams[name] = stream
        return stream

    def publish(self, name: str, message) -> None:
        self._publishers[name].publish(message)

    def close(self):
        for publisher in (self._description, *self._publishers.values()):
            self._node.destroy_publisher(publisher)
        self._publishers.clear()
        self._streams.clear()

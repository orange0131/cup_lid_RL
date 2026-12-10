"""Latest-value ROS sensors for Inspect observations."""

from dataclasses import dataclass
from itertools import count
import math
import uuid

import numpy as np

from ..core.embodiment import NativeStream
from ..core.ros import image_array


class Sensor:
    def __init__(
        self, topic, *, frame_id="", timestamp_source="publisher", max_age_s=None
    ):
        if not topic.startswith("/") or timestamp_source not in ("publisher", "sensor"):
            raise ValueError(
                "sensors need an absolute topic and a publisher or sensor timestamp source"
            )
        if max_age_s is not None and (not math.isfinite(max_age_s) or max_age_s <= 0):
            raise ValueError("sensor max_age_s must be finite and positive")
        self.topic, self.frame_id = topic, frame_id
        self.timestamp_source, self.max_age_s = timestamp_source, max_age_s
        self._sample = None
        self._identity = uuid.uuid4().hex
        self._sequence = count()

    @property
    def stream(self):
        return NativeStream("ros2", self.topic, self.message_type)

    def open(self, ros, stream=None):
        self._ros = ros
        ros.subscribe(stream or self.stream, self._receive)

    def _receive(self, message):
        self._sample = (message, f"{self._identity}:{next(self._sequence)}")

    def missing(self):
        return f"sensor {self.topic}" if self._sample is None else None

    def forget(self):
        self._sample = None

    def sample(self):
        sample = self._sample
        if sample is None:
            raise ValueError(f"{self.topic} has no sample")
        message, sample_id = sample
        header = message.header
        stamp = header.stamp.sec * 10**9 + header.stamp.nanosec
        if header.stamp.sec < 0 or not 0 <= header.stamp.nanosec < 10**9:
            raise ValueError(f"{self.topic} has an invalid source timestamp")
        if self.frame_id and header.frame_id != self.frame_id:
            raise ValueError(
                f"{self.topic} frame {header.frame_id!r} does not match {self.frame_id!r}"
            )
        if self.max_age_s is not None:
            age = (self._ros.clock.now_ns() - stamp) / 1e9
            if abs(age) > self.max_age_s:
                raise ValueError(
                    f"{self.topic} source time differs from the observation clock by {age:.3f} s"
                )
        values, encoding = self.decode(message)
        return values, dict(
            kind=self.kind,
            sample_id=sample_id,
            stamp_ns=stamp,
            clock_id=self._ros.clock.id,
            timestamp_source=self.timestamp_source,
            frame_id=header.frame_id,
            encoding=encoding,
            unit=self.unit,
        )


class ImageSensor(Sensor):
    message_type = "sensor_msgs/msg/Image"

    def __init__(self, topic, height, width, *, kind="image", encoding="", **kwargs):
        super().__init__(topic, **kwargs)
        if height <= 0 or width <= 0:
            raise ValueError("image sensors need a positive size")
        choices = {
            "": (np.uint8, 3),
            "rgb8": (np.uint8, 3),
            "bgr8": (np.uint8, 3),
            "mono8": (np.uint8, 1),
            "16UC1": (np.uint16, 1),
            "32FC1": (np.float32, 1),
        }
        if encoding not in choices or kind not in ("image", "tactile", "depth"):
            raise ValueError("unsupported sensor kind or image encoding")
        if (kind == "depth") != (encoding in ("16UC1", "32FC1")):
            raise ValueError(
                "depth requires 16UC1 or 32FC1; visual images require uint8 encoding"
            )
        dtype, channels = choices[encoding]
        self.height, self.width, self.kind = height, width, kind
        self.encoding, self.dtype = encoding, np.dtype(dtype).name
        self.shape, self.is_image = (height, width, channels), kind != "depth"
        self.unit = {"16UC1": "mm", "32FC1": "m"}.get(encoding, "intensity")

    def decode(self, message):
        allowed = (self.encoding,) if self.encoding else ("rgb8", "bgr8")
        if message.encoding not in allowed:
            raise ValueError(
                f"{self.topic} encoding {message.encoding!r} does not match {allowed}"
            )
        pixels = image_array(message)
        if pixels.shape != self.shape:
            raise ValueError(
                f"{self.topic} sends shape {pixels.shape}, expected {self.shape}"
            )
        encoding = message.encoding
        if encoding == "bgr8":
            pixels, encoding = pixels[..., ::-1], "rgb8"
        return pixels.astype(self.dtype, order="C", copy=True), encoding

    def image(self):
        values, metadata = self.sample()
        return values, metadata["stamp_ns"]


class WrenchSensor(Sensor):
    message_type = "geometry_msgs/msg/WrenchStamped"
    kind, is_image = "wrench", False
    shape, dtype, unit = (6,), "float64", "N,N,N,N*m,N*m,N*m"

    def decode(self, message):
        if not message.header.frame_id:
            raise ValueError(f"{self.topic} wrench requires a coordinate frame")
        force, torque = message.wrench.force, message.wrench.torque
        values = np.array(
            [force.x, force.y, force.z, torque.x, torque.y, torque.z], dtype=np.float64
        )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{self.topic} wrench must contain six finite values")
        return values, ""


@dataclass
class SensorConfig:
    kind: str = ""
    topic: str = ""
    height: int = 0
    width: int = 0
    encoding: str = ""
    frame_id: str = ""
    timestamp_source: str = "publisher"
    max_age_s: float = 0.5

    def build(self):
        options = dict(
            frame_id=self.frame_id,
            timestamp_source=self.timestamp_source,
            max_age_s=self.max_age_s,
        )
        if self.kind == "wrench":
            if self.height or self.width or self.encoding:
                raise ValueError(
                    "wrench sensors do not have image dimensions or encoding"
                )
            return WrenchSensor(self.topic, **options)
        return ImageSensor(
            self.topic,
            self.height,
            self.width,
            kind=self.kind,
            encoding=self.encoding,
            **options,
        )

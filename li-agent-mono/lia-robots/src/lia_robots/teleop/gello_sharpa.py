"""GELLO arm input plus retargeted Sharpa glove targets, without command publishers."""

import threading
import time
import uuid

import numpy as np

from ..core.ros import Ros
from ..robots.devices import sharpa
from .gello import GelloInput


class GelloSharpaInput:
    def __init__(self, settings):
        self.arm = GelloInput(settings)
        self.config, self.identity = self.arm.config, dict(self.arm.identity)
        self.codec = sharpa("left")
        self._lock = threading.Lock()
        self._sample = self._error = None
        self.topic = settings.get("glove_topic", "/teleop/sharpa/left/target")
        if self.topic == "/sharpa/left/command" or not self.topic.startswith("/"):
            self.arm.close()
            raise ValueError("glove input must use a separate absolute input topic")
        try:
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import JointState

            self.ros = Ros("expo_glove_" + uuid.uuid4().hex[:8])
            self.ros.node.create_subscription(
                JointState, self.topic, self._on_target, qos_profile_sensor_data
            )
            deadline = time.monotonic() + self.config.ready_timeout
            while True:
                try:
                    self.hand_sample()
                    break
                except RuntimeError as error:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "Sharpa glove input did not become ready: " + str(error)
                        ) from error
                    time.sleep(0.01)
        except BaseException:
            self.arm.close()
            if hasattr(self, "ros"):
                self.ros.close()
            raise
        self.identity.update(
            glove_topic=self.topic, glove_joint_names=list(self.codec.joints)
        )

    def _on_target(self, message):
        try:
            if (
                len(message.name) != 22
                or len(set(message.name)) != 22
                or set(message.name) != set(self.codec.joints)
            ):
                raise ValueError(
                    "glove targets must name exactly the canonical 22 left Sharpa joints"
                )
            value = self.codec.decode(message)
            stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
            if stamp <= 0 or not np.isfinite(value).all():
                raise ValueError("invalid glove target or source timestamp")
            with self._lock:
                self._sample = value.copy(), stamp, time.monotonic()
        except ValueError as error:
            with self._lock:
                self._error = str(error)

    def hand_sample(self):
        with self._lock:
            sample, error = self._sample, self._error
        if error is not None:
            raise ValueError(error)
        if sample is None:
            raise RuntimeError("no retargeted Sharpa glove input on " + self.topic)
        value, stamp, received = sample
        if (
            not 0 <= self.ros.clock.now_ns() / 1e9 - stamp <= 0.1
            or not 0 <= time.monotonic() - received <= 0.1
        ):
            raise RuntimeError("Sharpa glove input is stale or in the future")
        return value.copy(), stamp

    def reset(self):
        self.arm.reset()
        self.hand_sample()

    def poll(self):
        return self.arm.poll()

    def close(self):
        try:
            self.arm.close()
        finally:
            self.ros.close()

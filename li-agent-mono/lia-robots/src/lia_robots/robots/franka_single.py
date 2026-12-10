"""The left FR3v2 alone, sharing Lia's ROS control and stop contracts."""

from dataclasses import dataclass, field
from functools import partial
from importlib.resources import files
import math
import threading
import uuid

import numpy as np
from omegaconf import OmegaConf
from inspect_robots.types import Observation

from ..core.embodiment import Chain, Model, NativeStream
from ..core.ros import Ros
from .devices import fr3v2
from .dual_franka import ArmConfig, CameraConfig
from .model_resources import bundle_resources
from .parts import Camera, TrajectoryArm
from .ros_embodiment import RosEmbodiment


@dataclass
class SingleFrankaConfig:
    arm_backend: str = "trajectory"
    teleop_backend: str = "gello_impedance"
    robot_type: str = "franka_single"
    robot_id: str = ""
    device_id: str = ""
    control_hz: float = 20.0
    use_sim_time: bool = False
    max_state_age_s: float = 0.3
    max_image_age_s: float = 0.5
    startup_timeout_s: float = 30.0
    hold_timeout_s: float = 0.5
    left_arm: ArmConfig = field(
        default_factory=lambda: ArmConfig(
            "/left/franka/joint_states",
            "/left/left_arm_controller/follow_joint_trajectory",
            max_velocity=0.5,
        )
    )
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    def validate(self):
        if self.arm_backend not in {"trajectory", "streaming_impedance"}:
            raise ValueError("arm_backend must be trajectory or streaming_impedance")
        if self.teleop_backend not in {"gello_impedance", "streaming_impedance"}:
            raise ValueError(
                "teleop_backend must be gello_impedance or streaming_impedance"
            )
        if self.robot_type != "franka_single" or not self.robot_id:
            raise ValueError("franka_single robot_type and a robot_id required")
        for name in (
            "control_hz",
            "max_state_age_s",
            "max_image_age_s",
            "startup_timeout_s",
            "hold_timeout_s",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.hold_timeout_s <= 1 / self.control_hz:
            raise ValueError("hold timeout must exceed a control period")
        if (
            not math.isfinite(self.left_arm.max_velocity)
            or not 0 < self.left_arm.max_velocity <= 1
        ):
            raise ValueError("arm max_velocity must lie in (0, 1] rad/s")
        topics = [
            self.left_arm.state_topic,
            self.left_arm.action,
            *(c.topic for c in self.cameras.values()),
        ]
        if not all(t.startswith("/") for t in topics) or len(set(topics)) != len(
            topics
        ):
            raise ValueError("devices require distinct absolute ROS names")
        if any(
            not key or key == "joint_pos" or c.height <= 0 or c.width <= 0
            for key, c in self.cameras.items()
        ):
            raise ValueError("cameras require distinct names and positive dimensions")


def config(config_file=None, **overrides):
    cfg = OmegaConf.to_object(
        OmegaConf.merge(
            OmegaConf.structured(SingleFrankaConfig),
            OmegaConf.load(config_file) if config_file else {},
            overrides,
        )
    )
    cfg.validate()
    return cfg


def _cameras(cfg):
    return {
        key: Camera(c.topic, c.height, c.width, max_age_s=cfg.max_image_age_s)
        for key, c in cfg.cameras.items()
    }


def franka_single(
    config_file=None, *, with_cameras=True, control_mode="timed_trajectory", **overrides
):
    cfg = config(config_file, **overrides)
    if not cfg.use_sim_time and not cfg.device_id.strip():
        raise ValueError(
            "real left arm requires its physical device_id for exclusive control"
        )
    path = files("lia_robots") / "resources/models/franka_single/robot.urdf"
    urdf, codec = path.read_text(), fr3v2("left")
    from .streaming_arm import StreamingArm
    from .gello_impedance import GelloImpedanceEmbodiment

    if control_mode == "timed_trajectory":
        body_type, arm_type = (
            (GelloImpedanceEmbodiment, StreamingArm)
            if cfg.arm_backend == "streaming_impedance"
            else (RosEmbodiment, TrajectoryArm)
        )
    elif control_mode == "gello_impedance":
        from .gello_impedance import GelloImpedanceArm, GelloImpedanceEmbodiment

        body_type, arm_type = (
            GelloImpedanceEmbodiment,
            (
                StreamingArm
                if cfg.teleop_backend == "streaming_impedance"
                else GelloImpedanceArm
            ),
        )
    elif control_mode == "expo_intervention":
        from .franka_intervention import InterventionArm, InterventionFranka

        body_type, arm_type = (
            InterventionFranka,
            partial(
                InterventionArm,
                policy_backend=cfg.arm_backend,
                teleop_backend=cfg.teleop_backend,
            ),
        )
    else:
        raise ValueError("unsupported single Franka control mode")
    body = body_type(
        name=cfg.robot_type,
        robot_id=cfg.robot_id,
        groups=(
            arm_type(
                "left_arm",
                codec,
                cfg.left_arm.state_topic,
                cfg.left_arm.action,
                cfg.left_arm.max_velocity,
                hold_tolerance=cfg.left_arm.hold_tolerance,
            ),
        ),
        cameras=_cameras(cfg) if with_cameras else {},
        model=Model(
            urdf,
            (
                Chain(
                    "left_arm",
                    "left_fr3v2_link0",
                    "left_fr3v2_link8",
                    codec.joints,
                    codec.joints,
                ),
            ),
            resources=bundle_resources(urdf, path.parent),
        ),
        command_inputs={},
        device_ids=(cfg.device_id,),
        control_hz=cfg.control_hz,
        use_sim_time=cfg.use_sim_time,
        max_state_age_s=cfg.max_state_age_s,
        startup_timeout_s=cfg.startup_timeout_s,
        hold_timeout_s=cfg.hold_timeout_s,
        trajectory_group="left_arm" if control_mode != "gello_impedance" else None,
    )

    body.arm_backend = cfg.arm_backend
    body.teleop_backend = cfg.teleop_backend
    return body


class ObservationNotReady(RuntimeError):
    pass


class FrankaObservationSource:
    """Read-only subscriptions; no action client, device lock or motion command."""

    def __init__(self, cfg, instruction):
        self.cfg, self.instruction = cfg, instruction
        self._lock = threading.Lock()
        self._state = self._error = None
        self._codec, self._cameras = fr3v2("left"), _cameras(cfg)

    def __enter__(self):
        self._ros = Ros(
            "pi05_observe_" + uuid.uuid4().hex[:8], use_sim_time=self.cfg.use_sim_time
        )
        try:
            self._ros.subscribe(
                NativeStream(
                    "ros2", self.cfg.left_arm.state_topic, "sensor_msgs/msg/JointState"
                ),
                self._on_state,
            )
            for camera in self._cameras.values():
                camera.open(self._ros)
        except BaseException:
            self._ros.close()
            raise
        return self

    @property
    def clock(self):
        return self._ros.clock

    def _on_state(self, message):
        try:
            values = self._codec.decode(message)
            stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
            if not np.isfinite(values).all() or stamp <= 0:
                raise ValueError(
                    "joint state requires finite positions and a source timestamp"
                )
            with self._lock:
                self._state = values, stamp
        except ValueError as error:
            with self._lock:
                self._error = error

    def get_observation(self):
        with self._lock:
            state, error = self._state, self._error
        if error is not None:
            raise ValueError("invalid joint feedback") from error
        if state is None:
            raise ObservationNotReady("left joint state missing")
        values, stamp = state
        age = self.clock.now_ns() / 1e9 - stamp
        if not 0 <= age <= self.cfg.max_state_age_s:
            raise ObservationNotReady("left joint state stale or in the future")
        images, times, metadata = {}, {}, {}
        for name, camera in self._cameras.items():
            if camera.missing():
                raise ObservationNotReady(f"camera {name} missing")
            try:
                images[name], metadata[name] = camera.sample()
            except ValueError as error:
                raise ObservationNotReady(str(error)) from error
            times[name] = metadata[name]["stamp_ns"] / 1e9
        return Observation(
            images=images,
            state={"joint_pos": values.copy()},
            instruction=self.instruction,
            state_time=stamp,
            image_times=times,
            extra={"clock_id": self.clock.id, "sensors": metadata},
        )

    def __exit__(self, *_):
        self._ros.close()

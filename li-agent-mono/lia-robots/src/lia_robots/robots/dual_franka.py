"""Two FR3v2 arms on JointTrajectoryControllers with a hand on each: the assembly of every franka_* embodiment.

Each franka_* module names its hands and their default topics, and offers `config()` to load an instance file
without building the embodiment, e.g. for a simulator that serves its devices. Real hardware and Isaac Sim
differ only in configuration: topics, device identities and `use_sim_time`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any
import xml.etree.ElementTree as ET

from omegaconf import OmegaConf

from ..core.calibration import load_mounts, mount
from ..core.config import NativeStreamConfig
from ..core.embodiment import Chain, EpisodeSetup, Model
from .devices import Codec, G20Slots, fr3v2
from .model_resources import bundle_resources
from .parts import Camera, G20Hand, Joints, PositionHand, TrajectoryArm
from .ros_embodiment import RosEmbodiment
from .sensors import SensorConfig

MAX_ARM_VELOCITY = 1.0


@dataclass
class ArmConfig:
    state_topic: str = ""
    action: str = ""
    max_velocity: float = 0.5
    hold_tolerance: Any = 0.0


@dataclass
class HandConfig:
    state_topic: str = ""
    command_topic: str = ""
    info_topic: str = ""
    hold_tolerance: Any = 0.0


@dataclass
class CameraConfig:
    topic: str = ""
    height: int = 0
    width: int = 0


@dataclass
class DualFrankaConfig:
    robot_type: str = ""
    robot_id: str = ""
    control_hz: float = 2.0
    use_sim_time: bool = False
    max_state_age_s: float = 0.5
    startup_timeout_s: float = 10.0
    hold_timeout_s: float = 2.0
    calibration_file: str | None = None
    device_ids: dict[str, str] = field(default_factory=dict)
    left_arm: ArmConfig = field(
        default_factory=lambda: ArmConfig(
            "/left/franka/joint_states",
            "/left/left_arm_controller/follow_joint_trajectory",
        )
    )
    right_arm: ArmConfig = field(
        default_factory=lambda: ArmConfig(
            "/right/franka/joint_states",
            "/right/right_arm_controller/follow_joint_trajectory",
        )
    )
    left_hand: HandConfig = field(default_factory=HandConfig)
    right_hand: HandConfig = field(default_factory=HandConfig)
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    sensors: dict[str, SensorConfig] = field(default_factory=dict)
    command_inputs: dict[str, NativeStreamConfig] = field(default_factory=dict)

    def validate(self):
        if not self.robot_id:
            raise ValueError("robot_id is required")
        if not (
            self.control_hz > 0
            and self.max_state_age_s > 0
            and self.startup_timeout_s > 0
        ):
            raise ValueError(
                "control_hz, max_state_age_s and startup_timeout_s must be positive"
            )
        for arm in (self.left_arm, self.right_arm):
            if not 0 < arm.max_velocity <= MAX_ARM_VELOCITY:
                raise ValueError(
                    f"arm max_velocity must be in (0, {MAX_ARM_VELOCITY}] rad/s"
                )
        topics = [
            self.left_arm.state_topic,
            self.left_arm.action,
            self.right_arm.state_topic,
            self.right_arm.action,
            *(
                topic
                for hand in (self.left_hand, self.right_hand)
                for topic in (hand.state_topic, hand.command_topic, hand.info_topic)
                if topic
            ),
            *(camera.topic for camera in self.cameras.values()),
            *(sensor.topic for sensor in self.sensors.values()),
        ]
        if not all(topic.startswith("/") for topic in topics) or len(
            set(topics)
        ) != len(topics):
            raise ValueError("every device needs its own absolute ROS name")
        if any(
            camera.height <= 0 or camera.width <= 0 for camera in self.cameras.values()
        ):
            raise ValueError("cameras need a positive size")
        if (
            set(self.cameras) & set(self.sensors)
            or "joint_pos" in self.sensors
            or any(not name for name in (*self.cameras, *self.sensors))
        ):
            raise ValueError(
                "sensor names must be nonempty and distinct from cameras and joint_pos"
            )
        for sensor in self.sensors.values():
            sensor.build()


type HandFactory = Callable[[str, HandConfig], Joints]


def position_hand(codec: Codec) -> HandFactory:
    return lambda name, hand: PositionHand(
        name,
        codec,
        hand.state_topic,
        hand.command_topic,
        hold_tolerance=hand.hold_tolerance,
    )


def g20_hand(side: str) -> HandFactory:
    def build(name, hand):
        if not hand.info_topic:
            raise ValueError(f"{name} is a G20 and needs its info_topic")
        return G20Hand(
            name,
            G20Slots(side),
            hand.state_topic,
            hand.command_topic,
            hand.info_topic,
            hold_tolerance=hand.hold_tolerance,
        )

    return build


def load_config(
    robot_type: str, hands: dict, config_file: str | None, overrides: dict
) -> DualFrankaConfig:
    """Merge `hands` defaults, `config_file` and `overrides`; the file must not name another robot_type."""
    config = OmegaConf.to_object(
        OmegaConf.merge(
            OmegaConf.structured(DualFrankaConfig),
            {"robot_type": robot_type, **hands},
            OmegaConf.load(config_file) if config_file else {},
            overrides,
        )
    )
    if config.robot_type != robot_type:
        raise ValueError(
            f"{config_file} configures {config.robot_type}, not {robot_type}"
        )
    config.validate()
    return config


def dual_franka(
    config: DualFrankaConfig,
    left_hand: HandFactory,
    right_hand: HandFactory,
    *,
    setup: EpisodeSetup | None = None,
) -> RosEmbodiment:
    model_path = (
        files("lia_robots") / "resources" / "models" / config.robot_type / "robot.urdf"
    )
    urdf = model_path.read_text()
    if config.calibration_file:
        urdf = mount(
            urdf,
            load_mounts(
                config.calibration_file,
                robot_type=config.robot_type,
                robot_id=config.robot_id,
            ),
        )
    arms = tuple(
        TrajectoryArm(
            f"{side}_arm",
            fr3v2(side),
            arm.state_topic,
            arm.action,
            arm.max_velocity,
            hold_tolerance=arm.hold_tolerance,
        )
        for side, arm in (("left", config.left_arm), ("right", config.right_arm))
    )
    groups = (
        *arms,
        left_hand("left_hand", config.left_hand),
        right_hand("right_hand", config.right_hand),
    )
    bounds = {
        joint.get("name"): (
            float(joint.find("limit").get("lower")),
            float(joint.find("limit").get("upper")),
        )
        for joint in ET.fromstring(urdf).findall("joint")
        if joint.get("type") != "fixed" and joint.find("mimic") is None
    }
    return RosEmbodiment(
        name=config.robot_type,
        robot_id=config.robot_id,
        groups=groups,
        cameras={
            key: Camera(camera.topic, camera.height, camera.width)
            for key, camera in config.cameras.items()
        },
        sensors={key: sensor.build() for key, sensor in config.sensors.items()},
        model=Model(
            urdf,
            tuple(
                Chain(
                    arm.name,
                    f"{side}_fr3v2_link0",
                    f"{side}_fr3v2_link8",
                    arm.codec.joints,
                    arm.codec.joints,
                )
                for side, arm in zip(("left", "right"), arms)
            ),
            tuple(
                coordinate
                for group in groups
                for coordinate in group.codec.coordinates(bounds)
            ),
            resources=bundle_resources(urdf, model_path.parent),
        ),
        command_inputs={
            key: stream.resolve() for key, stream in config.command_inputs.items()
        },
        device_ids=tuple(config.device_ids.values()),
        control_hz=config.control_hz,
        use_sim_time=config.use_sim_time,
        max_state_age_s=config.max_state_age_s,
        startup_timeout_s=config.startup_timeout_s,
        hold_timeout_s=config.hold_timeout_s,
        setup=setup,
    )

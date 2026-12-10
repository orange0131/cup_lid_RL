"""The existing single FR3 streaming backend with the left Sharpa device."""

from dataclasses import dataclass, field, fields, replace
from importlib.resources import files
from xml.etree import ElementTree as ET

import numpy as np
from omegaconf import OmegaConf
from inspect_robots.types import Observation

from ..core.embodiment import Chain, Model
from .arm_hand import ArmHand
from .devices import fr3v2, sharpa
from .dual_franka import HandConfig
from .franka_single import (
    SingleFrankaConfig,
    FrankaObservationSource,
    ObservationNotReady,
    _cameras,
)
from .gello_impedance import GelloImpedanceEmbodiment
from .model_resources import bundle_resources
from .parts import PositionHand
from .streaming_arm import StreamingArm


@dataclass
class Config(SingleFrankaConfig):
    robot_type: str = "franka_single_sharpa"
    control_hz: float = 30.0
    arm_backend: str = "streaming_impedance"
    hand_device_id: str = ""
    left_hand: HandConfig = field(
        default_factory=lambda: HandConfig(
            state_topic="/sharpa/left/joint_states",
            command_topic="/sharpa/left/command",
            hold_tolerance=0.01,
        )
    )

    def validate(self):
        SingleFrankaConfig.validate(replace(self, robot_type="franka_single"))
        if (
            self.robot_type != "franka_single_sharpa"
            or self.arm_backend != "streaming_impedance"
            or self.control_hz != 30
        ):
            raise ValueError(
                "single Sharpa deployment requires the existing streaming backend at 30 Hz"
            )
        if (
            not self.hand_device_id
            or not self.left_hand.state_topic.startswith("/")
            or not self.left_hand.command_topic.startswith("/")
        ):
            raise ValueError(
                "Sharpa physical identity and absolute state/command topics required"
            )


def config(config_file=None, **overrides):
    cfg = OmegaConf.to_object(
        OmegaConf.merge(
            OmegaConf.structured(Config),
            OmegaConf.load(config_file) if config_file else {},
            overrides,
        )
    )
    cfg.validate()
    return cfg


def franka_single_sharpa_arm(config_file=None, **overrides):
    """Control only the seven arm joints using the Sharpa station's arm settings."""
    from .franka_single import franka_single

    cfg = config(config_file, **overrides)
    values = {item.name: getattr(cfg, item.name) for item in fields(SingleFrankaConfig)}
    values.update(robot_type="franka_single", cameras={})
    return franka_single(with_cameras=False, **values)


def left_model():
    path = files("lia_robots") / "resources/models/franka_lsharpa_rg20/robot.urdf"
    root = ET.fromstring(path.read_text())
    links = {"left_fr3v2_link0"}
    joints = set()
    changed = True
    while changed:
        changed = False
        for node in root.findall("joint"):
            if (
                node.find("parent").attrib["link"] in links
                and node.find("child").attrib["link"] not in links
            ):
                links.add(node.find("child").attrib["link"])
                joints.add(node.attrib["name"])
                changed = True
    for node in list(root):
        if (node.tag == "link" and node.attrib["name"] not in links) or (
            node.tag == "joint" and node.attrib["name"] not in joints
        ):
            root.remove(node)
    urdf = ET.tostring(root, encoding="unicode")
    arm = fr3v2("left")
    return Model(
        urdf,
        (
            Chain(
                "left_arm",
                "left_fr3v2_link0",
                "left_fr3v2_link8",
                arm.joints,
                arm.joints,
            ),
        ),
        resources=bundle_resources(urdf, path.parent),
    )


def franka_single_sharpa(
    config_file=None,
    *,
    with_cameras=True,
    recover_hand=False,
    intervention=False,
    **overrides,
):
    cfg = config(config_file, **overrides)
    if type(recover_hand) is not bool:
        raise ValueError("recover_hand must be boolean")
    hand_type, hand_options = PositionHand, {}
    if recover_hand:
        from .sharpa_hand import SharpaRecoveryHand

        hand_type = SharpaRecoveryHand
        hand_options = dict(
            recovery_step_rad=min(0.03, cfg.left_arm.max_velocity / cfg.control_hz),
            max_state_age_s=cfg.max_state_age_s,
        )
    arm_type, arm_options, body_type = StreamingArm, {}, GelloImpedanceEmbodiment
    if intervention:
        from .franka_intervention import InterventionArm, InterventionFranka

        arm_type, body_type = InterventionArm, InterventionFranka
        arm_options = dict(
            policy_backend="streaming_impedance", teleop_backend="streaming_impedance"
        )
    group = ArmHand(
        arm_type(
            "left_arm",
            fr3v2("left"),
            cfg.left_arm.state_topic,
            cfg.left_arm.action,
            cfg.left_arm.max_velocity,
            hold_tolerance=cfg.left_arm.hold_tolerance,
            **arm_options,
        ),
        hand_type(
            "left_hand",
            sharpa("left"),
            cfg.left_hand.state_topic,
            cfg.left_hand.command_topic,
            hold_tolerance=cfg.left_hand.hold_tolerance,
            **hand_options,
        ),
    )
    body = body_type(
        name=cfg.robot_type,
        robot_id=cfg.robot_id,
        groups=(group,),
        cameras=_cameras(cfg) if with_cameras else {},
        model=left_model(),
        command_inputs={},
        device_ids=(cfg.device_id, cfg.hand_device_id),
        control_hz=cfg.control_hz,
        use_sim_time=cfg.use_sim_time,
        max_state_age_s=cfg.max_state_age_s,
        startup_timeout_s=cfg.startup_timeout_s,
        hold_timeout_s=cfg.hold_timeout_s,
        trajectory_group=group.name,
    )
    body.arm_backend = "streaming_impedance"
    body.teleop_backend = "streaming_impedance"
    return body


class SharpaObservationSource(FrankaObservationSource):
    def __init__(self, cfg, instruction):
        super().__init__(cfg, instruction)
        self._hand = None
        self._hand_codec = sharpa("left")

    def __enter__(self):
        super().__enter__()
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState

        self._ros.node.create_subscription(
            JointState,
            self.cfg.left_hand.state_topic,
            self._on_hand,
            qos_profile_sensor_data,
        )
        return self

    def _on_hand(self, message):
        try:
            values = self._hand_codec.decode(message)
            stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
            if stamp <= 0 or not np.isfinite(values).all():
                raise ValueError("invalid measured Sharpa state")
            with self._lock:
                self._hand = values, stamp
        except ValueError as error:
            with self._lock:
                self._error = str(error)

    def get_observation(self):
        obs = super().get_observation()
        with self._lock:
            hand = self._hand
        if (
            hand is None
            or not 0 <= self.clock.now_ns() / 1e9 - hand[1] <= self.cfg.max_state_age_s
        ):
            raise ObservationNotReady("Sharpa measured state missing or stale")
        return Observation(
            images=obs.images,
            state={"joint_pos": np.r_[obs.state["joint_pos"], hand[0]]},
            instruction=obs.instruction,
            state_time=min(obs.state_time, hand[1]),
            image_times=obs.image_times,
            extra=obs.extra,
        )

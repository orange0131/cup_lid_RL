"""Recorded left-arm home target and joint-space cosine motion, without model or ROS access."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from .protocol import JOINT_NAMES
from .rtc import TimedPlan


@dataclass(frozen=True)
class HomeConfig:
    target: tuple[float, ...]
    duration_s: float = 8.0
    tolerance_rad: float = 0.02
    timeout_s: float = 30.0
    send_timeout_s: float = 3.0
    lead_time_s: float = 0.02
    hold_other_joints: bool = False
    joint_names: tuple[str, ...] = JOINT_NAMES

    def __post_init__(self):
        target = np.asarray(self.target, dtype=float)
        names = tuple(self.joint_names)
        if (
            not names
            or len(set(names)) != len(names)
            or any(not isinstance(name, str) or not name for name in names)
            or target.shape != (len(names),)
            or not np.isfinite(target).all()
        ):
            raise ValueError(
                "home requires one finite joint angle per unique named coordinate"
            )
        object.__setattr__(self, "joint_names", names)
        object.__setattr__(self, "target", tuple(float(v) for v in target))
        if type(self.hold_other_joints) is not bool:
            raise ValueError("home hold_other_joints must be boolean")
        for name in (
            "duration_s",
            "tolerance_rad",
            "timeout_s",
            "send_timeout_s",
            "lead_time_s",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"home {name} must be finite and positive")
        if self.duration_s > 120:
            raise ValueError("home duration cannot exceed 120 seconds")

    @classmethod
    def from_file(cls, path, **overrides):
        values = json.loads(Path(path).read_text())
        if (
            not isinstance(values, dict)
            or values.get("schema") != "mix_drinks/drag_teaching_home/v1"
            or values.get("side") != "left"
        ):
            raise ValueError(
                "home file must declare the recorded left-arm radians schema"
            )
        if "joint_names" in values and tuple(values["joint_names"]) != JOINT_NAMES:
            raise ValueError("home file must use the trained left-arm joint order")
        return cls(values.get("joint_position_rad", ()), **overrides)

    def validate_action_space(self, action_space):
        labels = tuple(action_space.semantics.dim_labels or ())
        if (
            action_space.shape != (len(labels),)
            or len(set(labels)) != len(labels)
            or not set(self.joint_names).issubset(labels)
            or (not self.hold_other_joints and len(labels) != len(self.joint_names))
            or action_space.semantics.control_mode != "joint_pos"
        ):
            raise ValueError(
                "home requires named left-arm joint position coordinates; extra joints require explicit hold"
            )
        indices = [labels.index(name) for name in self.joint_names]
        if (
            action_space.low is None
            or action_space.high is None
            or np.asarray(action_space.low).shape != action_space.shape
            or np.asarray(action_space.high).shape != action_space.shape
            or not np.all(
                (np.asarray(action_space.low)[indices] <= self.target)
                & (self.target <= np.asarray(action_space.high)[indices])
            )
        ):
            raise ValueError("recorded home target exceeds device joint limits")

    def body_target(self, action_space, *, current=None):
        self.validate_action_space(action_space)
        labels = tuple(action_space.semantics.dim_labels)
        if len(labels) == len(self.joint_names):
            return np.array(
                [self.target[self.joint_names.index(name)] for name in labels]
            )
        current = np.asarray(current, dtype=float)
        if current.shape != action_space.shape or not np.isfinite(current).all():
            raise ValueError("home requires measured positions for all held joints")
        target = current.copy()
        target[[labels.index(name) for name in self.joint_names]] = self.target
        if not np.all(
            (np.asarray(action_space.low) <= target)
            & (target <= np.asarray(action_space.high))
        ):
            raise ValueError("home held joint position exceeds device joint limits")
        return target


def home_plan(current, config, action_space, *, control_hz):
    current = np.asarray(current, dtype=float)
    if current.shape != action_space.shape or not np.isfinite(current).all():
        raise ValueError(
            "home requires a finite measured starting position for every joint"
        )
    if not math.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("home requires a positive control rate")
    target = config.body_target(action_space, current=current)
    times = np.linspace(
        0.0, config.duration_s, max(10, math.ceil(config.duration_s * control_hz)) + 1
    )
    eased = 0.5 - 0.5 * np.cos(np.pi * times / config.duration_s)
    positions = current[None] + eased[:, None] * (target - current)
    return TimedPlan(times, positions, config.lead_time_s, {"operation": "home"})

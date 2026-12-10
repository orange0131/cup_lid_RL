"""Lia's Embodiment: an Inspect Robots Embodiment that also declares its clock, native streams and model,
and can be stopped or handed to a native command input.

Each concrete embodiment stands alone. Native streams let recorders and teleop read high-bandwidth data at
its source, without a second codec; the clock aligns them with observations; the model lets anyone compute
kinematics from the one calibration the embodiment itself uses.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
import hashlib
import math
from typing import Protocol
import xml.etree.ElementTree as ET

from inspect_robots.embodiment import Embodiment as InspectEmbodiment
from inspect_robots.types import Observation


@dataclass(frozen=True)
class NativeStream:
    """Data published at its source in the publisher's own protocol, e.g. ("ros2", "/cam0/color/image_raw",
    "sensor_msgs/msg/Image").

    The message type defines the payload; every sample carries its own time in the embodiment's clock.
    """

    protocol: str
    address: str
    message_type: str

    def __post_init__(self):
        if not (self.protocol and self.address and self.message_type):
            raise ValueError("native streams need protocol, address and message_type")


@dataclass(frozen=True)
class Chain:
    """A serial chain from link `base` to link `tip`.

    `joints` are action `dim_labels` ordered from base to tip, in their URDF units; `urdf_joints` names each
    one in the URDF, so an identity mapping repeats `joints`.
    """

    name: str
    base: str
    tip: str
    joints: tuple[str, ...]
    urdf_joints: tuple[str, ...]

    def __post_init__(self):
        if len(self.urdf_joints) != len(self.joints) or len(
            set(self.urdf_joints)
        ) != len(self.urdf_joints):
            raise ValueError(
                f"chain {self.name} must map each joint to a distinct URDF joint"
            )


@dataclass(frozen=True)
class JointCoordinate:
    """A device coordinate mapped to a URDF joint by offset + scale * position."""

    joint: str
    model_joint: str
    scale: float = 1.0
    offset: float = 0.0

    def __post_init__(self):
        if (
            not self.joint
            or not self.model_joint
            or not math.isfinite(self.scale)
            or self.scale == 0
        ):
            raise ValueError("joint coordinates need names and a finite nonzero scale")
        if not math.isfinite(self.offset):
            raise ValueError("joint coordinate offset must be finite")


@dataclass(frozen=True)
class Model:
    """Calibrated URDF; resources is a ZIP keyed by its mesh/texture filenames."""

    urdf: str
    chains: tuple[Chain, ...]
    coordinates: tuple[JointCoordinate, ...] = ()
    resources: bytes = field(default=b"", repr=False)

    @cached_property
    def _state_coordinates(self):
        names = tuple(
            joint.attrib["name"]
            for joint in ET.fromstring(self.urdf).findall("joint")
            if joint.attrib["type"] != "fixed" and joint.find("mimic") is None
        )
        aliases = {
            urdf: public
            for chain in self.chains
            for public, urdf in zip(chain.joints, chain.urdf_joints, strict=True)
        }
        coordinates = tuple(self.coordinates) or tuple(
            JointCoordinate(aliases.get(name, name), name) for name in names
        )
        if (
            len(coordinates) != len(names)
            or {c.model_joint for c in coordinates} != set(names)
            or len({c.joint for c in coordinates}) != len(coordinates)
        ):
            raise ValueError(
                "model coordinates must map every independent joint exactly once"
            )
        return coordinates

    def state(self, positions: Mapping[str, float]) -> dict[str, float]:
        """Convert complete named device positions to URDF units without clipping measurements."""
        coordinates = self._state_coordinates
        names = {c.joint for c in coordinates}
        if set(positions) != names:
            raise ValueError(
                f"device state joints differ: missing={names - set(positions)}, unknown={set(positions) - names}"
            )
        state = {
            c.model_joint: c.offset + c.scale * float(positions[c.joint])
            for c in coordinates
        }
        if any(not math.isfinite(value) for value in state.values()):
            raise ValueError("device state must contain finite positions")
        return state

    @property
    def state_coordinates(self) -> tuple[JointCoordinate, ...]:
        return self._state_coordinates

    def device_state(self, positions: Mapping[str, float]) -> dict[str, float]:
        coordinates = self.state_coordinates
        if set(positions) != {coordinate.model_joint for coordinate in coordinates}:
            raise ValueError("model state must name every independent joint")
        result = {
            coordinate.joint: (
                float(positions[coordinate.model_joint]) - coordinate.offset
            )
            / coordinate.scale
            for coordinate in coordinates
        }
        if any(not math.isfinite(value) for value in result.values()):
            raise ValueError("model state must contain finite positions")
        return result

    @cached_property
    def digest(self) -> str:
        """Identifies `urdf`, letting any backend verify it loaded this exact model."""
        return hashlib.sha256(self.urdf.encode()).hexdigest()


class Clock(Protocol):
    """The time base of observations and native samples, e.g. ROS time: system time on hardware, /clock in simulation.

    `Observation.state_time` and `image_times` are seconds of this clock.
    """

    id: str

    def now_ns(self) -> int: ...

    def wait_until(self, time_ns: int, *, timeout_s: float) -> bool:
        """Return True once the clock reaches `time_ns`, or False as soon as it jumps.

        Raises TimeoutError when `time_ns` is not reached within `timeout_s` of wall time, so a stalled
        simulation never blocks forever.
        """


class EpisodeSetup(Protocol):
    """Prepares the world for each episode inside `reset()`, such as a simulator reset or an operator check.

    Its capabilities, e.g. "seedable" or "auto_reset", join the embodiment's.
    """

    capabilities: frozenset[str]

    def __call__(self, embodiment: Embodiment, scene, seed: int | None) -> None: ...


class Embodiment(InspectEmbodiment, Protocol):
    """`native_streams`, `command_inputs` and `model` are available from construction; `clock` from the first
    `reset()` until `close()`. One caller drives it; `get_observation()` and `stop()` may run concurrently
    with `step()` and each other. The caller serializes `reset()` and `close()` with observation reads.

    With a `joint_pos` action space, `state["joint_pos"]` follows the action's `dim_labels`. Between steps the
    embodiment tracks the last action, and holds position once its hold timeout, longer than one control
    period, passes without a step.
    """

    @property
    def clock(self) -> Clock: ...

    @property
    def native_streams(self) -> Mapping[str, NativeStream]:
        """Keyed by name; a stream whose data also appears in observations shares its observation key."""

    @property
    def command_inputs(self) -> Mapping[str, NativeStream]:
        """Native joint-command streams, such as teleop mappers, whose messages name joints by `dim_labels`."""

    @property
    def model(self) -> Model: ...

    def get_observation(self) -> Observation:
        """Read the latest samples after a successful reset, preserving source times and sample identities.

        Does not send commands, renew the command hold timeout, pace control or wait for new samples.
        Samples may repeat or come from different capture times. Existing validity and fault checks apply.
        """

    def route(self, source: str | None) -> None:
        """Hand control to a command input, or with None take it back and hold position.

        While routed, `step()` raises SafetyAbort; `get_observation()` and native streams remain available.
        """

    def stop(self) -> None:
        """Cancel motion and any route, then hold position, preempting a `step()` in progress.

        Returns once state newer than the stop confirms the hold. Otherwise it raises EmbodimentFault and
        latches it, as a device fault does: `step()` and `route()` raise EmbodimentFault until a `stop()`
        is confirmed.
        """

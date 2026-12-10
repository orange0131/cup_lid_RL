"""Joint codecs: each device's public joints, limits and the JointState its ROS driver speaks."""

from __future__ import annotations

import json
from typing import Protocol

import numpy as np

from ..core.embodiment import JointCoordinate

FR3V2_LIMITS = (
    (-2.9007400166666666, 2.9007400166666666),
    (-1.8360900166666667, 1.8360900166666667),
    (-2.9007400166666666, 2.9007400166666666),
    (-3.077020016666667, -0.11693708333333333),
    (-2.87630335, 2.87630335),
    (0.43982265, 4.62163335),
    (-3.05083335, 3.05083335),
)

WUJI_JOINTS = (
    "thumb_cmc_flex",
    "thumb_cmc_abd",
    "thumb_mcp",
    "thumb_ip",
    "index_finger_mcp_flex",
    "index_finger_mcp_abd",
    "index_finger_pip",
    "index_finger_dip",
    "middle_finger_mcp_flex",
    "middle_finger_mcp_abd",
    "middle_finger_pip",
    "middle_finger_dip",
    "ring_finger_mcp_flex",
    "ring_finger_mcp_abd",
    "ring_finger_pip",
    "ring_finger_dip",
    "pinky_mcp_flex",
    "pinky_mcp_abd",
    "pinky_pip",
    "pinky_dip",
)
_WUJI_FINGER = ((-1.047, 1.57), (-0.698, 0.698), (-1.047, 2.094), (-1.047, 1.57))
WUJI_LIMITS = (
    (-1.187, 1.291),
    (-1.484, 0.698),
    (-1.047, 1.57),
    (-1.047, 1.57),
    *_WUJI_FINGER * 4,
)

SHARPA_JOINTS = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)
_SHARPA_FINGER = (
    (-0.17453293, 1.5708),
    (-0.3491, 0.3491),
    (0.0, 1.7453),
    (0.0, 1.3963),
)
SHARPA_LIMITS = (
    (-0.1745, 1.9199),
    (-0.3491, 0.3491),
    (-0.5236, 1.3963),
    (-0.3491, 0.3491),
    (0.0, 1.7453),
    *_SHARPA_FINGER * 3,
    (0.0, 0.2618),
    *_SHARPA_FINGER,
)

G20_WIRE = (
    "Thumb Base",
    "Index Finger Base",
    "Middle Finger Base",
    "Ring Finger Base",
    "Pinky Finger Base",
    "Thumb Abduction",
    "Index Finger Abduction",
    "Middle Finger Abduction",
    "Ring Finger Abduction",
    "Pinky Finger Abduction",
    "Thumb Horizontal Abduction",
    "Reserved",
    "Reserved",
    "Reserved",
    "Reserved",
    "Thumb Tip",
    "Index Finger Tip",
    "Middle Finger Tip",
    "Ring Finger Tip",
    "Pinky Finger Tip",
)
G20_SLOTS = (
    (0, "thumb_base"),
    (1, "index_finger_base"),
    (2, "middle_finger_base"),
    (3, "ring_finger_base"),
    (4, "pinky_finger_base"),
    (5, "thumb_abduction"),
    (6, "index_finger_abduction"),
    (7, "middle_finger_abduction"),
    (8, "ring_finger_abduction"),
    (9, "pinky_finger_abduction"),
    (10, "thumb_horizontal_abduction"),
    (15, "thumb_tip"),
    (16, "index_finger_tip"),
    (17, "middle_finger_tip"),
    (18, "ring_finger_tip"),
    (19, "pinky_finger_tip"),
)


class Codec(Protocol):
    joints: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    unit: str

    def decode(self, message) -> np.ndarray:
        """Positions in `joints` order from a JointState; raises ValueError on a malformed one."""

    def encode(self, positions: np.ndarray, stamp): ...

    def coordinates(self, bounds) -> tuple[JointCoordinate, ...]: ...


class NamedJoints:
    """A driver that names each joint in JointState, accepting either its public or its wire name."""

    def __init__(self, joints, wire, limits, unit="rad"):
        self.joints, self.wire, self.unit = tuple(joints), tuple(wire), unit
        self.lower, self.upper = (
            np.array(bound, dtype=float) for bound in zip(*limits, strict=True)
        )
        if not len(self.joints) == len(self.wire) == len(self.lower):
            raise ValueError("joints, wire names and limits must align")

    def decode(self, message) -> np.ndarray:
        if len(message.name) != len(message.position):
            raise ValueError("JointState names and positions differ in length")
        values = dict(zip(message.name, message.position))
        try:
            return np.array(
                [
                    values[public] if public in values else values[wire]
                    for public, wire in zip(self.joints, self.wire)
                ],
                dtype=float,
            )
        except KeyError as missing:
            raise ValueError(f"JointState lacks joint {missing}") from None

    def coordinates(self, bounds):
        return tuple(JointCoordinate(name, name) for name in self.joints)

    def encode(self, positions, stamp):
        from sensor_msgs.msg import JointState

        message = JointState(
            name=list(self.wire), position=[float(value) for value in positions]
        )
        message.header.stamp = stamp
        return message


# LinkerHand SDK 2052625c, l20_r_derict / range_to_arc_right: the URDF joint and polarity of each active slot.
G20_MODEL = (
    ("thumb_cmc_pitch", -1),
    ("index_mcp_pitch", -1),
    ("middle_mcp_pitch", -1),
    ("ring_mcp_pitch", -1),
    ("pinky_mcp_pitch", -1),
    ("thumb_cmc_roll", -1),
    ("index_mcp_roll", 1),
    ("middle_mcp_roll", 1),
    ("ring_mcp_roll", 1),
    ("pinky_mcp_roll", 1),
    ("thumb_cmc_yaw", -1),
    ("thumb_mcp", -1),
    ("index_pip", -1),
    ("middle_pip", -1),
    ("ring_pip", -1),
    ("pinky_pip", -1),
)


class G20Slots:
    """LinkerHand G20: twenty wire slots, sixteen active, positions in integer counts 0..255.

    Count 0 sits at a URDF joint's lower limit when its polarity is +1, at its upper limit when -1.
    """

    unit = "count"

    def __init__(self, side: str):
        self.joints = tuple(f"{side}_{name}" for _, name in G20_SLOTS)
        self.model_joints = tuple(f"{side}_g20_{name}" for name, _ in G20_MODEL)
        self.lower, self.upper = (
            np.zeros(len(G20_SLOTS)),
            np.full(len(G20_SLOTS), 255.0),
        )
        self._polarity = np.array([polarity for _, polarity in G20_MODEL], dtype=float)

    def to_angles(self, counts, lower, upper) -> np.ndarray:
        """URDF angles of `model_joints`, whose limits are `lower` and `upper`, for active-slot counts."""
        zero = np.where(self._polarity < 0, upper, lower)
        return (
            zero
            + self._polarity * (np.asarray(upper) - lower) * np.asarray(counts) / 255
        )

    def to_counts(self, angles, lower, upper) -> np.ndarray:
        zero = np.where(self._polarity < 0, upper, lower)
        return (
            (np.asarray(angles) - zero)
            * 255
            / (self._polarity * (np.asarray(upper) - lower))
        )

    def coordinates(self, bounds):
        lower, upper = np.array([bounds[name] for name in self.model_joints]).T
        offset = self.to_angles(np.zeros(len(self.joints)), lower, upper)
        scale = self._polarity * (upper - lower) / 255
        return tuple(
            JointCoordinate(public, model, float(slope), float(zero))
            for public, model, slope, zero in zip(
                self.joints, self.model_joints, scale, offset, strict=True
            )
        )

    def decode(self, message) -> np.ndarray:
        if tuple(message.name) != G20_WIRE or len(message.position) != len(G20_WIRE):
            raise ValueError("G20 state must carry the driver's twenty named slots")
        counts = np.array(
            [message.position[slot] for slot, _ in G20_SLOTS], dtype=float
        )
        if not np.all((self.lower <= counts) & (counts <= self.upper)):
            raise ValueError("G20 counts must lie within 0..255")
        return counts

    def encode(self, positions, stamp):
        from sensor_msgs.msg import JointState

        slots = [0.0] * len(G20_WIRE)
        for (slot, _), count in zip(G20_SLOTS, np.rint(positions), strict=True):
            slots[slot] = float(count)
        message = JointState(name=list(G20_WIRE), position=slots)
        message.header.stamp = stamp
        return message


def check_g20_info(text: str) -> None:
    info = json.loads(text)
    if not isinstance(info, dict) or info.get("hand_joint") != "G20":
        raise ValueError("hand driver does not report a G20")
    faults = info.get("fault")
    if not isinstance(faults, list) or not faults or any(faults):
        raise ValueError(f"G20 reports fault state {faults!r}")


def fr3v2(side: str) -> NamedJoints:
    wire = tuple(f"fr3v2_joint{index}" for index in range(1, 8))
    return NamedJoints((f"{side}_{name}" for name in wire), wire, FR3V2_LIMITS)


def wuji(side: str) -> NamedJoints:
    return NamedJoints(
        (f"{side[0]}_{name}" for name in WUJI_JOINTS),
        (
            f"{side}_finger{finger}_joint{joint}"
            for finger in range(1, 6)
            for joint in range(1, 5)
        ),
        WUJI_LIMITS,
    )


def sharpa(side: str) -> NamedJoints:
    return NamedJoints(
        (f"{side}_{name}" for name in SHARPA_JOINTS), SHARPA_JOINTS, SHARPA_LIMITS
    )

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.embodiment import Chain, Model
from ..core.limits import JointBounds
from ..core.motion import MotionLimits


def transform(value):
    value = np.asarray(value, dtype=float)
    if (
        value.shape != (4, 4)
        or not np.all(np.isfinite(value))
        or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or not np.allclose(
            value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-6, rtol=0
        )
        or not np.isclose(np.linalg.det(value[:3, :3]), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("pose must be a finite rigid 4x4 transform")
    return value


def reaches(actual, target):
    return (
        np.linalg.norm(actual[:3, 3] - target[:3, 3]) <= 1e-4
        and Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude() <= 1e-3
    )


@dataclass
class ChainModel:
    chain: Chain
    urdf: str
    lower: np.ndarray
    upper: np.ndarray
    velocity: np.ndarray

    def joints(self, value):
        value = np.asarray(value, dtype=float)
        if (
            value.shape != self.lower.shape
            or not np.all(np.isfinite(value))
            or not np.all((self.lower <= value) & (value <= self.upper))
        ):
            raise ValueError("joint vector must be finite and within model limits")
        return value.copy()

    def limits(self, requested):
        velocity, acceleration = requested.arrays(len(self.lower))
        return MotionLimits(np.minimum(velocity, self.velocity), acceleration)


class RobotModel:
    def __init__(self, model: Model, *, start_state_tolerance=0.0):
        self.model = model
        root = ET.fromstring(model.urdf)
        self.links = {link.attrib["name"]: link for link in root.findall("link")}
        joints = root.findall("joint")
        self.joints = {joint.attrib["name"]: joint for joint in joints}
        if len(self.joints) != len(joints) or len(self.links) != len(
            root.findall("link")
        ):
            raise ValueError("duplicate model names")
        self.bounds = {}
        self.reference = {}
        for name, joint in self.joints.items():
            kind = joint.attrib["type"]
            if kind not in ("fixed", "revolute", "continuous", "prismatic"):
                raise ValueError(f"unsupported joint type {kind}")
            if kind == "fixed" or joint.find("mimic") is not None:
                continue
            limit = joint.find("limit")
            low, high = (
                (-np.inf, np.inf)
                if kind == "continuous"
                else (float(limit.attrib["lower"]), float(limit.attrib["upper"]))
            )
            if np.isnan(low) or np.isnan(high) or low > high:
                raise ValueError(f"invalid limits for {name}")
            self.bounds[name] = (low, high)
            self.reference[name] = float(np.clip(0, low, high))
        self._start_bounds = JointBounds(
            tuple(self.bounds),
            [bounds[0] for bounds in self.bounds.values()],
            [bounds[1] for bounds in self.bounds.values()],
            tolerance=start_state_tolerance,
        )
        self.chains = {}
        parents = {joint.find("child").attrib["link"]: joint for joint in joints}
        for chain in model.chains:
            if (
                chain.name in self.chains
                or chain.base not in self.links
                or chain.tip not in self.links
            ):
                raise ValueError(f"invalid chain {chain.name}")
            path, link, seen = [], chain.tip, set()
            while link != chain.base:
                if link in seen or link not in parents:
                    raise ValueError(f"chain {chain.name} does not connect base to tip")
                seen.add(link)
                joint = parents[link]
                path.append(joint)
                link = joint.find("parent").attrib["link"]
            path.reverse()
            names = tuple(j.attrib["name"] for j in path if j.attrib["type"] != "fixed")
            if (
                names != chain.urdf_joints
                or not names
                or len(set(chain.joints)) != len(names)
                or any(name not in self.bounds for name in names)
            ):
                raise ValueError(
                    f"chain {chain.name} must list every independent joint in base-to-tip order"
                )
            lower, upper = np.array([self.bounds[name] for name in names]).T
            velocities = np.array(
                [
                    float(self.joints[name].find("limit").attrib["velocity"])
                    for name in names
                ]
            )
            if (
                not np.all(np.isfinite([lower, upper, velocities]))
                or np.any(velocities <= 0)
                or np.any(lower >= upper)
            ):
                raise ValueError(
                    f"chain {chain.name} needs finite position and positive velocity limits"
                )
            serial = ET.Element("robot", name=chain.name)
            ET.SubElement(serial, "link", name=chain.base)
            for joint in path:
                ET.SubElement(serial, "link", name=joint.find("child").attrib["link"])
                serial.append(deepcopy(joint))
            self.chains[chain.name] = ChainModel(
                chain, ET.tostring(serial, encoding="unicode"), lower, upper, velocities
            )

    def chain(self, name):
        try:
            return self.chains[name]
        except KeyError:
            raise ValueError(f"unknown chain {name!r}") from None

    def state(self, values):
        if set(values) != set(self.bounds):
            raise ValueError(
                f"start needs all independent URDF joints; missing={set(self.bounds) - set(values)}, "
                f"unknown={set(values) - set(self.bounds)}"
            )
        result = {name: float(values[name]) for name in self.bounds}
        positions, adjustments = self._start_bounds.normalize(list(result.values()))
        return dict(zip(result, positions.tolist())), adjustments

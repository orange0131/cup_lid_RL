"""Timed Cartesian cutting paths and local joint-space solving."""

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class CutParameters:
    rate: float = 30.0
    hold_duration: float = 2.0
    approach_duration: float = 6.0
    precut_duration: float = 2.0
    cut_duration: float = 32.0
    retract_duration: float = 3.0
    translate_duration: float = 2.0
    return_duration: float = 1.0
    strokes_per_cut: int = 10
    bottom_strokes: int = 3
    stroke_amplitude: float = 0.04
    stroke_ramp_duration: float = 1.0
    precut_descent: float = 0.025
    descent: float = 0.05
    cut_offsets_y: tuple[float, ...] = (0.0, -0.014)
    approach_offset: tuple[float, float, float] = (-0.02, -0.105, 0.04)


def generate_cut_path(start_pose, cut_orientation, parameters: CutParameters):
    """Return seconds and base-to-tip poses; all offsets use the same base frame."""
    p = parameters
    positive = (
        p.rate,
        p.approach_duration,
        p.precut_duration,
        p.cut_duration,
        p.retract_duration,
        p.translate_duration,
        p.return_duration,
        p.strokes_per_cut,
        p.stroke_amplitude,
        p.precut_descent,
        p.descent,
    )
    if any(not math.isfinite(v) or v <= 0 for v in positive):
        raise ValueError(
            "sampling rate, motion durations, strokes and distances must be positive"
        )
    if (
        not math.isfinite(p.hold_duration)
        or p.hold_duration < 0
        or p.bottom_strokes < 0
        or not 0 <= p.stroke_ramp_duration <= p.cut_duration / 2
    ):
        raise ValueError("invalid hold, bottom strokes or stroke ramp")
    if (
        not p.cut_offsets_y
        or not np.isfinite((*p.cut_offsets_y, *p.approach_offset)).all()
    ):
        raise ValueError("finite cut offsets required")
    start = np.asarray(start_pose, dtype=float)
    orientation = np.asarray(cut_orientation, dtype=float)
    poses = [start.copy()]

    def append(duration, position_at, first_rotation, last_rotation=None):
        steps = round(duration * p.rate)
        rotvec = (
            Rotation.from_matrix(last_rotation @ first_rotation.T).as_rotvec()
            if last_rotation is not None
            else None
        )
        for step in range(1, steps + 1):
            u = step / steps
            pose = np.eye(4)
            pose[:3, 3] = position_at(u)
            pose[:3, :3] = (
                Rotation.from_rotvec(rotvec * _smooth(u)).as_matrix() @ first_rotation
                if rotvec is not None
                else first_rotation
            )
            poses.append(pose)

    def move(first, last, duration, first_rotation=orientation, last_rotation=None):
        append(
            duration,
            lambda u: first + (last - first) * _smooth(u),
            first_rotation,
            last_rotation,
        )

    def saw(origin, duration, strokes, descent, ramp_in, ramp_out):
        def position(u):
            ramp = p.stroke_ramp_duration / duration
            envelope = 1.0
            if ramp_in and ramp > 0 and u < ramp:
                envelope = _smooth(u / ramp)
            if ramp_out and ramp > 0 and u > 1 - ramp:
                envelope = _smooth((1 - u) / ramp)
            return origin + np.array(
                (
                    p.stroke_amplitude * envelope * math.sin(2 * math.pi * strokes * u),
                    0.0,
                    -descent * _smooth(u),
                )
            )

        append(duration, position, orientation)

    ready = start[:3, 3]
    top = ready + np.asarray(p.approach_offset)
    move(ready, ready, p.hold_duration, start[:3, :3])
    move(ready, top, p.approach_duration, start[:3, :3], orientation)
    for index, offset in enumerate(p.cut_offsets_y):
        cut_top = top + np.array((0.0, offset, 0.0))
        contact = cut_top - np.array((0.0, 0.0, p.precut_descent))
        bottom = contact - np.array((0.0, 0.0, p.descent))
        move(cut_top, contact, p.precut_duration)
        saw(
            contact,
            p.cut_duration,
            p.strokes_per_cut,
            p.descent,
            True,
            p.bottom_strokes == 0,
        )
        if p.bottom_strokes:
            saw(
                bottom,
                p.cut_duration * p.bottom_strokes / p.strokes_per_cut,
                p.bottom_strokes,
                0.0,
                False,
                True,
            )
        move(bottom, cut_top, p.retract_duration)
        if index + 1 < len(p.cut_offsets_y):
            next_top = top + np.array((0.0, p.cut_offsets_y[index + 1], 0.0))
            move(cut_top, next_top, p.translate_duration)
    raised = ready.copy()
    raised[2] = cut_top[2]
    move(cut_top, raised, p.translate_duration)
    move(raised, ready, p.return_duration, orientation, start[:3, :3])
    return np.arange(len(poses)) / p.rate, np.stack(poses)


@dataclass(frozen=True)
class _Joint:
    origin: np.ndarray
    axis: np.ndarray
    index: int | None


class KinematicChain:
    """URDF chain with FK and seeded damped least-squares IK; no device access."""

    def __init__(self, joints, lower, upper, velocity):
        self._joints = joints
        self.lower_limits, self.upper_limits, self.velocity_limits = (
            lower,
            upper,
            velocity,
        )

    @classmethod
    def from_urdf(cls, path, *, base_link, tip_link, movable_joint_names):
        by_child = {
            j.find("child").get("link"): j
            for j in ET.parse(path).getroot().findall("joint")
        }
        elements, link = [], tip_link
        while link != base_link:
            if link not in by_child:
                raise ValueError(f"{tip_link!r} is not descended from {base_link!r}")
            joint = by_child[link]
            elements.append(joint)
            link = joint.find("parent").get("link")
        indices = {name: i for i, name in enumerate(movable_joint_names)}
        limits = np.full((len(indices), 3), np.nan)
        joints = []
        for element in reversed(elements):
            name, kind = element.get("name"), element.get("type")
            index = indices.get(name)
            if kind != "fixed" and (
                kind not in ("revolute", "continuous") or index is None
            ):
                raise ValueError(f"unsupported movable joint: {name}")
            if index is not None:
                limit = element.find("limit")
                limits[index] = [
                    float(limit.attrib[k]) for k in ("lower", "upper", "velocity")
                ]
            origin, axis = element.find("origin"), element.find("axis")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                transform[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
            axis = np.fromstring(
                axis.get("xyz", "1 0 0") if axis is not None else "1 0 0", sep=" "
            )
            if index is not None and np.linalg.norm(axis) == 0:
                raise ValueError(f"zero revolute axis: {name}")
            joints.append(
                _Joint(
                    transform,
                    axis / np.linalg.norm(axis) if index is not None else axis,
                    index,
                )
            )
        if not np.isfinite(limits).all():
            raise ValueError("requested joints or limits missing from URDF chain")
        return cls(joints, *limits.T)

    def _evaluate(self, positions):
        pose = np.eye(4)
        count = len(self.lower_limits)
        origins, axes = np.zeros((count, 3)), np.zeros((count, 3))
        for joint in self._joints:
            pose = pose @ joint.origin
            if joint.index is not None:
                origins[joint.index] = pose[:3, 3]
                axes[joint.index] = pose[:3, :3] @ joint.axis
                rotation = np.eye(4)
                rotation[:3, :3] = Rotation.from_rotvec(
                    joint.axis * positions[joint.index]
                ).as_matrix()
                pose = pose @ rotation
        jacobian = np.vstack((np.cross(axes, pose[:3, 3] - origins).T, axes.T))
        return pose, jacobian

    def fk(self, positions):
        return self._evaluate(positions)[0]

    def solve(self, target, seed):
        positions = np.asarray(seed, dtype=float).copy()
        for _ in range(80):
            actual, jacobian = self._evaluate(positions)
            error = _pose_error(target, actual)
            if np.linalg.norm(error[:3]) <= 2e-6 and np.linalg.norm(error[3:]) <= 2e-6:
                return positions
            step = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 1e-8 * np.eye(6), error
            )
            norm = np.linalg.norm(step)
            if norm > 0.12:
                step *= 0.12 / norm
            positions = np.clip(
                positions + step, self.lower_limits + 1e-5, self.upper_limits - 1e-5
            )
        error = _pose_error(target, self.fk(positions))
        raise RuntimeError(
            f"IK did not converge: position error={np.linalg.norm(error[:3]):.3e} m, "
            f"orientation error={np.linalg.norm(error[3:]):.3e} rad"
        )


def solve_path(chain, times, poses, seed):
    """Solve sequentially with the preceding sample as seed; preserve every timestamp."""
    times, poses = np.asarray(times), np.asarray(poses)
    if (
        len(times) < 2
        or len(times) != len(poses)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("path requires matching poses and increasing finite times")
    positions = [np.asarray(seed, dtype=float).copy()]
    for index, pose in enumerate(poses[1:], 1):
        try:
            positions.append(chain.solve(pose, positions[-1]))
        except RuntimeError as error:
            raise RuntimeError(f"sample {index}: {error}") from error
    positions = np.asarray(positions)
    if not np.isfinite(positions).all():
        raise ValueError("generated trajectory contains nonfinite joint values")
    if np.any(positions < chain.lower_limits) or np.any(positions > chain.upper_limits):
        raise ValueError("generated trajectory exceeds joint position limits")
    velocity = np.abs(np.diff(positions, axis=0)) / np.diff(times)[:, None]
    if np.any(velocity > chain.velocity_limits):
        raise ValueError("generated trajectory exceeds velocity limits")
    for pose, q in zip(poses, positions, strict=True):
        error = _pose_error(pose, chain.fk(q))
        if np.linalg.norm(error[:3]) > 5e-6 or np.linalg.norm(error[3:]) > 5e-6:
            raise ValueError("generated trajectory failed FK validation")
    return positions


def _pose_error(target, actual):
    return np.r_[
        target[:3, 3] - actual[:3, 3],
        Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).as_rotvec(),
    ]


def _smooth(u):
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)

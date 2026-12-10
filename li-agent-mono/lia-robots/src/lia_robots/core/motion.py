"""Point-to-point planning contracts; computation never commands a device."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import numpy as np
import numpy.typing as npt
from scipy.interpolate import BPoly, PPoly

from .limits import BoundAdjustment


class PlanningError(RuntimeError):
    pass


def _array(value):
    value = np.asarray(value, dtype=float)
    return np.frombuffer(value.tobytes(), dtype=float).reshape(value.shape)


@dataclass(frozen=True)
class MotionLimits:
    velocity: npt.ArrayLike
    acceleration: npt.ArrayLike

    def __post_init__(self):
        for name in ("velocity", "acceleration"):
            value = _array(getattr(self, name))
            if (
                value.ndim > 1
                or not value.size
                or not np.all(np.isfinite(value) & (value > 0))
            ):
                raise ValueError(f"{name} limits must be finite and positive")
            object.__setattr__(self, name, value)

    def arrays(self, size):
        return tuple(
            np.broadcast_to(value, (size,))
            for value in (self.velocity, self.acceleration)
        )


@dataclass(frozen=True)
class Trajectory:
    """Timed knots with optional derivatives, in `joints` order and URDF units."""

    joints: tuple[str, ...]
    times: np.ndarray
    positions: np.ndarray
    model_digest: str
    start_adjustments: tuple[BoundAdjustment, ...] = ()
    velocities: np.ndarray | None = None
    accelerations: np.ndarray | None = None

    def __post_init__(self):
        object.__setattr__(self, "joints", tuple(self.joints))
        object.__setattr__(self, "start_adjustments", tuple(self.start_adjustments))
        for name in ("times", "positions"):
            object.__setattr__(self, name, _array(getattr(self, name)))
        if (
            not self.joints
            or len(set(self.joints)) != len(self.joints)
            or self.times.ndim != 1
            or not len(self.times)
            or self.times[0] != 0
            or not np.all(np.isfinite(self.times))
            or not np.all(np.diff(self.times) > 0)
            or self.positions.shape != (len(self.times), len(self.joints))
            or not np.all(np.isfinite(self.positions))
            or not self.model_digest
        ):
            raise ValueError("invalid timed trajectory")
        for name in ("velocities", "accelerations"):
            value = getattr(self, name)
            if value is not None:
                value = _array(value)
                if value.shape != self.positions.shape or not np.all(
                    np.isfinite(value)
                ):
                    raise ValueError(f"invalid trajectory {name}")
                object.__setattr__(self, name, value)
        if self.accelerations is not None and self.velocities is None:
            raise ValueError("trajectory acceleration requires velocity")

    @classmethod
    def from_path(
        cls, joints, path, limits: MotionLimits, *, model_digest, start_adjustments=()
    ):
        path = np.asarray(path, dtype=float)
        if (
            path.ndim != 2
            or not len(path)
            or path.shape[1] != len(joints)
            or not np.all(np.isfinite(path))
        ):
            raise ValueError("path must contain finite joint vectors")
        velocity, acceleration = limits.arrays(len(joints))
        path = path[np.r_[True, np.any(np.diff(path, axis=0) != 0, axis=1)]]
        distance = abs(np.diff(path, axis=0))
        durations = np.max(
            np.maximum(
                1.875 * distance / velocity,
                np.sqrt((10 / np.sqrt(3)) * distance / acceleration),
            ),
            axis=1,
        )
        return cls(
            tuple(joints),
            np.r_[0.0, np.cumsum(durations)],
            path,
            model_digest,
            start_adjustments,
            np.zeros_like(path),
            np.zeros_like(path),
        )

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    @cached_property
    def _polynomial(self):
        values = [self.positions]
        if self.velocities is not None:
            values.append(self.velocities)
        if self.accelerations is not None:
            values.append(self.accelerations)
        return PPoly.from_bernstein_basis(
            BPoly.from_derivatives(self.times, list(zip(*values)))
        )

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not np.isfinite(time_s):
            raise ValueError("sample time must be finite")
        if time_s < 0 or time_s > self.duration or self.duration == 0:
            return (
                self.positions[0 if time_s <= 0 else -1].copy(),
                np.zeros(len(self.joints)),
                np.zeros(len(self.joints)),
            )
        return tuple(self._polynomial(time_s, nu=order) for order in range(3))

    def bounds(self, order=0):
        """Exact per-joint extrema of the interpolant or its derivatives."""
        if self.duration == 0:
            value = self.positions[0] if order == 0 else np.zeros(len(self.joints))
            return value.copy(), value.copy()
        polynomial = self._polynomial.derivative(order)
        low, high = (
            np.full(len(self.joints), np.inf),
            np.full(len(self.joints), -np.inf),
        )
        for segment, duration in enumerate(np.diff(self.times)):
            for joint in range(len(self.joints)):
                coefficients = polynomial.c[:, segment, joint]
                roots = np.roots(np.polyder(coefficients))
                interior = roots.real[
                    (abs(roots.imag) < 1e-9)
                    & (roots.real > 0)
                    & (roots.real < duration)
                ]
                values = np.polyval(coefficients, np.r_[0.0, interior, duration])
                low[joint], high[joint] = (
                    min(low[joint], values.min()),
                    max(high[joint], values.max()),
                )
        return low, high


class MotionPlanner(Protocol):
    def plan(
        self,
        chain: str,
        start: Mapping[str, float],
        goal: npt.ArrayLike,
        *,
        limits: MotionLimits,
    ) -> Trajectory:
        """Plan from a complete named URDF state to chain joint positions or a 4x4 base-to-tip pose.

        Joint goals follow Chain.joints in URDF units. Other joints remain fixed. Unsolved requests
        raise PlanningError, invalid inputs ValueError, and unavailable/timed-out services TimeoutError.
        A returned trajectory does not imply collision validation or execution.
        """

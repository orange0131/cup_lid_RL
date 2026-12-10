"""Joint bounds arithmetic shared by planning and device command preparation."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundAdjustment:
    joint: str
    measured: float
    corrected: float


class JointBounds:
    def __init__(self, names, lower, upper, *, tolerance=0.0):
        self.names = tuple(names)
        self.lower = np.array(lower, dtype=float, copy=True)
        self.upper = np.array(upper, dtype=float, copy=True)
        if (
            len(set(self.names)) != len(self.names)
            or self.lower.shape != (len(self.names),)
            or self.upper.shape != self.lower.shape
            or np.any(np.isnan(self.lower))
            or np.any(np.isnan(self.upper))
            or np.any(self.lower > self.upper)
        ):
            raise ValueError("invalid joint bounds")
        if isinstance(tolerance, Mapping):
            if set(tolerance) - set(self.names):
                raise ValueError(
                    f"unknown tolerance joints: {set(tolerance) - set(self.names)}"
                )
            tolerance = [tolerance.get(name, 0.0) for name in self.names]
        self.tolerance = np.broadcast_to(
            np.asarray(tolerance, dtype=float), self.lower.shape
        ).copy()
        if not np.all(np.isfinite(self.tolerance) & (self.tolerance >= 0)):
            raise ValueError("joint tolerance must be finite and nonnegative")

    def _project(self, values, tolerance):
        values = np.asarray(values, dtype=float)
        if values.shape != self.lower.shape:
            raise ValueError("joint positions have the wrong shape")
        bad = (
            ~np.isfinite(values)
            | (values < self.lower - tolerance)
            | (values > self.upper + tolerance)
        )
        if np.any(bad):
            details = "; ".join(
                f"{self.names[i]}={values[i]:.12g}, bounds=[{self.lower[i]}, {self.upper[i]}], "
                f"tolerance={tolerance[i]}"
                for i in np.flatnonzero(bad)
            )
            raise ValueError(f"joint positions outside bounds: {details}")
        return values, np.clip(values, self.lower, self.upper)

    def check(self, values):
        return self._project(values, np.zeros_like(self.tolerance))[1]

    def normalize(self, values):
        measured, corrected = self._project(values, self.tolerance)
        changes = tuple(
            BoundAdjustment(self.names[i], float(measured[i]), float(corrected[i]))
            for i in np.flatnonzero(measured != corrected)
        )
        return corrected, changes

"""Kinematics over an embodiment's Model. It only computes; it never touches devices.

Backends such as PyRoki in-process or MoveIt over ROS 2 each implement Kinematics and are
constructed from the Model; one that loads its model elsewhere must refuse a different `Model.digest`.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

type Joints = npt.NDArray[np.float64]
type Transform = npt.NDArray[np.float64]


class IKError(ValueError):
    """No solution satisfying the requested pose tolerances was found."""


class Kinematics(Protocol):
    """Joint vectors follow `Chain.joints`; poses are 4x4 transforms of the tip in the chain's base frame."""

    def fk(self, chain: str, q: Joints) -> Transform: ...

    def ik(self, chain: str, pose: Transform, seed: Joints) -> Joints:
        """Return an in-limit solution reaching `pose`, using `seed` as the initial preference.

        Numerical search may fail for reachable poses and does not guarantee the globally nearest solution.
        """

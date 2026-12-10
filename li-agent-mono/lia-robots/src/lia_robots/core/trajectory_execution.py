"""Optional in-process execution of timed model-space trajectories under a renewable control lease."""

from dataclasses import dataclass
import math
from typing import Protocol, runtime_checkable

from .motion import Trajectory


@dataclass(frozen=True)
class TrajectoryStatus:
    submission_id: str
    phase: str
    submitted_at_s: float
    accepted_at_s: float | None = None
    detail: str | None = None


@dataclass(frozen=True)
class TrajectoryCompletion:
    """Per-joint tolerances in trajectory joint order and units, plus endpoint grace."""

    position_tolerance: tuple[float, ...]
    velocity_tolerance: tuple[float, ...]
    timeout_s: float

    def __post_init__(self):
        for name in ("position_tolerance", "velocity_tolerance"):
            values = tuple(float(v) for v in getattr(self, name))
            if not values or any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError(
                    "trajectory completion tolerances must be finite and positive"
                )
            object.__setattr__(self, name, values)
        if len(self.position_tolerance) != len(self.velocity_tolerance):
            raise ValueError(
                "trajectory completion tolerances must name the same joints"
            )
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError(
                "trajectory completion timeout must be finite and positive"
            )


@runtime_checkable
class TimedTrajectoryControl(Protocol):
    """Stop/expiry invalidates the session. Observation reads never renew it.

    Submission preserves all supplied times; acceptance is distinct from completion.
    Optional start_at_s fixes the origin on the local monotonic clock instead of
    starting at controller receipt. A zero delay is allowed only with that origin.
    Optional completion specifies endpoint tolerances and the extra settling time;
    omitting it preserves the backend's defaults. It never renews the control lease.
    This optional contract does not change Inspect step() or add a remote RPC method.
    """

    def begin_trajectory_control(self) -> str: ...

    def submit_trajectory(
        self,
        session: str,
        trajectory: Trajectory,
        *,
        start_delay_s: float,
        start_at_s: float | None = None,
        completion: TrajectoryCompletion | None = None,
    ) -> TrajectoryStatus: ...

    def trajectory_status(self, session: str) -> TrajectoryStatus | None: ...

    def renew_control_lease(self, session: str) -> None: ...

    def stop(self) -> None: ...

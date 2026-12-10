"""A two-joint planar arm that moves at bounded joint speed in real time, with no devices behind it."""

from __future__ import annotations

from collections.abc import Mapping
import threading
from types import MappingProxyType

import numpy as np
from inspect_robots.embodiment import RESETTABLE, SELF_PACED, EmbodimentInfo
from inspect_robots.errors import EmbodimentFault, SafetyAbort
from inspect_robots.spaces import (
    ActionSemantics,
    Box,
    ObservationSpace,
    StateField,
    StateSpec,
)
from inspect_robots.types import Observation, StepResult

from ..core.clock import MonotonicClock, Pacer
from ..core.control import command_guard
from ..core.embodiment import Chain, Model, NativeStream

_JOINTS = ("shoulder", "elbow")
_LOWER = np.array([-2.5, -2.5])
_UPPER = np.array([2.5, 2.5])
_URDF = """<robot name="lia_mock">
  <link name="base"/><link name="upper"/><link name="fore"/><link name="tcp"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="1" velocity="1"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper"/><child link="fore"/><origin xyz="0.3 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="1" velocity="1"/>
  </joint>
  <joint name="tool" type="fixed"><parent link="fore"/><child link="tcp"/><origin xyz="0.25 0 0"/></joint>
</robot>
"""


class MockEmbodiment:
    """Its command inputs are declared only: nothing consumes them, so a routed mock holds still.

    `stops_confirm` and `inject_fault()` let tests drive the fault contract.
    """

    def __init__(
        self,
        *,
        control_hz: float = 20.0,
        hold_timeout_s: float = 0.5,
        max_velocity: float = 1.0,
        command_inputs: Mapping[str, NativeStream] | None = None,
    ):
        if not hold_timeout_s > 1 / control_hz:
            raise ValueError("hold_timeout_s must exceed one control period")
        if not max_velocity > 0:
            raise ValueError("max_velocity must be positive")
        self.info = EmbodimentInfo(
            name="lia_mock",
            action_space=Box(
                (len(_JOINTS),),
                _LOWER,
                _UPPER,
                ActionSemantics(
                    "joint_pos",
                    dim_labels=_JOINTS,
                    max_step=(max_velocity / control_hz,) * len(_JOINTS),
                ),
            ),
            observation_space=ObservationSpace(
                state=StateSpec((StateField("joint_pos", (len(_JOINTS),), "rad"),))
            ),
            control_hz=control_hz,
            is_simulated=True,
            capabilities=frozenset({RESETTABLE, SELF_PACED}),
        )
        self.clock = MonotonicClock()
        self.native_streams: Mapping[str, NativeStream] = MappingProxyType({})
        self.command_inputs: Mapping[str, NativeStream] = MappingProxyType(
            dict(command_inputs or {})
        )
        self.model = Model(_URDF, (Chain("arm", "base", "tcp", _JOINTS, _JOINTS),))
        self.stops_confirm = True
        self._pacer = Pacer(self.clock, control_hz)
        self._velocity = max_velocity
        self._hold_timeout_ns = round(hold_timeout_s * 1e9)
        self._lock = threading.Lock()
        self._route: str | None = None
        self._fault: str | None = None
        self._observation_ready = False
        self._instruction = None
        self._settle(np.zeros(len(_JOINTS)))

    def reset(self, scene, *, seed: int | None = None) -> Observation:
        with command_guard(), self._lock:
            self._refuse_if_faulted()
            self._route = None
            self._settle(np.zeros(len(_JOINTS)))
            self._instruction = scene.instruction
            self._observation_ready = True
        self._pacer.restart()
        return self.get_observation()

    def step(self, action) -> StepResult:
        target = np.asarray(action.data, dtype=float)
        if target.shape != _LOWER.shape or not np.all(
            (_LOWER <= target) & (target <= _UPPER)
        ):
            raise ValueError(
                "action must hold one finite position within limits per joint"
            )
        with command_guard(), self._lock:
            self._refuse_if_faulted()
            if self._route is not None:
                raise SafetyAbort(f"control is routed to {self._route}")
            now = self.clock.now_ns()
            self._move(now, target, hold_at=now + self._hold_timeout_ns)
        self._pacer.wait()
        return StepResult(self.get_observation())

    def route(self, source: str | None) -> None:
        if source is not None and source not in self.command_inputs:
            raise ValueError(f"unknown command input {source!r}")
        with command_guard(), self._lock:
            self._refuse_if_faulted()
            self._hold()
            self._route = source

    def stop(self) -> None:
        with self._lock:
            self._route = None
            self._hold()
            if not self.stops_confirm:
                self._fault = "stop was not confirmed"
                raise EmbodimentFault(self._fault)
            self._fault = None

    def inject_fault(self, message: str) -> None:
        with self._lock:
            self._hold()
            self._fault = message

    def close(self) -> None:
        with self._lock:
            self._observation_ready = False

    def _refuse_if_faulted(self):
        if self._fault is not None:
            raise EmbodimentFault(self._fault)

    def _settle(self, positions):
        self._origin = self._target = positions
        self._started_ns = self._hold_at_ns = self.clock.now_ns()

    def _positions(self, now_ns):
        elapsed_s = max(0, min(now_ns, self._hold_at_ns) - self._started_ns) / 1e9
        reach = self._velocity * elapsed_s
        return self._origin + np.clip(self._target - self._origin, -reach, reach)

    def _move(self, now_ns, target, *, hold_at):
        self._origin = self._positions(now_ns)
        self._target, self._started_ns, self._hold_at_ns = target, now_ns, hold_at

    def _hold(self):
        now = self.clock.now_ns()
        self._move(now, self._positions(now), hold_at=now)

    def get_observation(self) -> Observation:
        with self._lock:
            if not self._observation_ready:
                raise RuntimeError("reset() must complete before reading observations")
            self._refuse_if_faulted()
            now = self.clock.now_ns()
            return Observation(
                state={"joint_pos": self._positions(now)},
                state_time=now / 1e9,
                instruction=self._instruction,
            )

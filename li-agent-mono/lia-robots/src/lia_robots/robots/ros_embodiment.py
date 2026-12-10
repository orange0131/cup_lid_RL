"""A Lia Embodiment composed of ROS parts: joint groups that together form the action, and cameras.

A step only dispatches; whatever goes wrong afterwards latches a fault that the next call raises.
Only `stop()` waits, for every group to confirm its hold.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
import math
import threading
import time
from types import MappingProxyType
import uuid

import numpy as np
from inspect_robots.approver import DeltaLimitApprover, GuardrailContribution
from inspect_robots.embodiment import SELF_PACED, EmbodimentInfo
from inspect_robots.errors import EmbodimentFault, SafetyAbort
from inspect_robots.spaces import (
    ActionSemantics,
    Box,
    CameraSpec,
    ObservationSpace,
    StateField,
    StateSpec,
)
from inspect_robots.types import Observation, StepResult

from ..core.clock import Pacer
from ..core.control import command_guard
from ..core.embodiment import EpisodeSetup, Model, NativeStream
from ..core.lock import DeviceLock
from ..core.limits import JointBounds
from ..core.ros import Ros
from ..core.trajectory_execution import TrajectoryCompletion
from .parts import Camera, Joints, TrajectoryArm
from .sensors import Sensor

_STOP_TIMEOUT_S = 2.0


class _JointLimitApprover:
    def __init__(self, bounds):
        self.bounds = bounds

    def review(self, action, store):
        try:
            target, changes = self.bounds.normalize(action.data)
        except ValueError as error:
            raise SafetyAbort(str(error)) from error
        if not changes:
            return action
        DeltaLimitApprover.rewind_reference(store, target)
        return replace(
            action,
            data=target,
            meta={
                **action.meta,
                "clamped": True,
                "limit_adjustments": [asdict(change) for change in changes],
            },
        )


class RosEmbodiment:
    """The action is every group's joints in group order; `state["joint_pos"]` matches it.

    The first `reset()` connects. Each reset then stops, lets `setup` prepare the episode, and waits for
    every part to report afresh. Devices named in `device_ids` belong to this embodiment alone while connected.
    """

    def __init__(
        self,
        *,
        name: str,
        robot_id: str,
        groups: tuple[Joints, ...],
        cameras: Mapping[str, Camera],
        model: Model,
        command_inputs: Mapping[str, NativeStream],
        device_ids=(),
        control_hz: float,
        use_sim_time: bool,
        max_state_age_s: float,
        startup_timeout_s: float,
        hold_timeout_s: float = 2.0,
        setup: EpisodeSetup | None = None,
        sensors: Mapping[str, Sensor] | None = None,
        trajectory_group: str | None = None,
    ):
        sensors = sensors or {}
        if not math.isfinite(hold_timeout_s) or hold_timeout_s <= 1 / control_hz:
            raise ValueError(
                "hold_timeout_s must be finite and exceed one control period"
            )
        self._hold_timeout_s = hold_timeout_s
        self._command_deadlines = {}
        self._watchdog_exit = threading.Event()
        self._watchdog = None
        if (
            set(cameras) & set(sensors)
            or "joint_pos" in sensors
            or any(not name for name in (*cameras, *sensors))
        ):
            raise ValueError("sensor names must be distinct from cameras and joint_pos")
        self._sensors = {**cameras, **sensors}
        self._groups = groups
        self._trajectory_group = None
        if trajectory_group is not None:
            if (
                len(groups) != 1
                or groups[0].name != trajectory_group
                or not all(
                    callable(getattr(groups[0], method, None))
                    for method in ("submit_trajectory", "trajectory_status")
                )
            ):
                raise ValueError(
                    "timed execution requires one explicitly selected trajectory-capable joint group"
                )
            self._trajectory_group = groups[0]
        self._trajectory_session = None
        self._trajectory_submission_id = None
        self._splits = np.cumsum([len(group.codec.joints) for group in groups])[:-1]
        self._lower = np.concatenate([group.codec.lower for group in groups])
        self._upper = np.concatenate([group.codec.upper for group in groups])
        self.info = EmbodimentInfo(
            name=name,
            action_space=Box(
                self._lower.shape,
                self._lower,
                self._upper,
                ActionSemantics(
                    "joint_pos",
                    dim_labels=tuple(
                        joint for group in groups for joint in group.codec.joints
                    ),
                    max_step=tuple(
                        None
                        if group.max_velocity is None
                        else group.max_velocity / control_hz
                        for group in groups
                        for _ in group.codec.joints
                    ),
                ),
            ),
            observation_space=ObservationSpace(
                cameras=tuple(
                    CameraSpec(key, *sensor.shape)
                    for key, sensor in self._sensors.items()
                    if sensor.is_image
                ),
                state=StateSpec(
                    (
                        StateField(
                            "joint_pos",
                            self._lower.shape,
                            "; ".join(
                                f"{group.name} {group.codec.unit}" for group in groups
                            ),
                        ),
                        *(
                            StateField(key, sensor.shape, sensor.unit, sensor.dtype)
                            for key, sensor in self._sensors.items()
                            if not sensor.is_image
                        ),
                    )
                ),
            ),
            control_hz=control_hz,
            is_simulated=use_sim_time,
            capabilities=frozenset(
                {
                    SELF_PACED,
                    *(setup.capabilities if setup else ()),
                    *({"timed_trajectory"} if trajectory_group is not None else ()),
                }
            ),
            environment_id=robot_id,
        )
        self.model = model
        self.native_streams: Mapping[str, NativeStream] = MappingProxyType(
            {key: sensor.stream for key, sensor in self._sensors.items()}
        )
        self.command_inputs: Mapping[str, NativeStream] = MappingProxyType(
            dict(command_inputs)
        )
        self._device_ids = tuple(identity for identity in device_ids if identity)
        self._period_s = 1 / control_hz
        self._use_sim_time = use_sim_time
        self._max_state_age_ns = round(max_state_age_s * 1e9)
        self._startup_timeout_s = startup_timeout_s
        self._setup = setup
        self._devices = DeviceLock()
        self._lock = threading.RLock()
        self._ros: Ros | None = None
        self._pacer: Pacer | None = None
        self._fault: str | None = None
        self._route: str | None = None
        self._input = None
        self._instruction: str | None = None
        self._observation_ready = False

    @property
    def clock(self):
        if self._ros is None:
            raise RuntimeError("the clock exists from the first reset()")
        return self._ros.clock

    @property
    def hold_tolerances(self):
        return {
            name: float(tolerance)
            for group in self._groups
            for name, tolerance in zip(
                group._bounds.names, group._bounds.tolerance, strict=True
            )
        }

    def contribute_guardrails(self, action_space):
        if (
            action_space.shape != self.info.action_space.shape
            or action_space.semantics != self.info.action_space.semantics
        ):
            raise ValueError(
                "joint guardrail requires the embodiment action coordinates"
            )
        bounds = JointBounds(
            self.info.action_space.semantics.dim_labels,
            self._lower,
            self._upper,
            tolerance=np.concatenate(
                [group._bounds.tolerance for group in self._groups]
            ),
        )
        return GuardrailContribution(
            approvers=(("device joint limits", _JointLimitApprover(bounds)),)
        )

    def reset(self, scene, *, seed: int | None = None) -> Observation:
        with command_guard():
            pass
        self._observation_ready = False
        if self._ros is None:
            self._connect()
        self.stop()
        with command_guard():
            pass
        if self._setup is not None:
            self._setup(self, scene, seed)
        for part in self._parts():
            part.forget()
        self._await_parts()
        self._instruction = scene.instruction
        self._pacer.restart()
        observation = self._observe()
        self._observation_ready = True
        return observation

    def get_observation(self) -> Observation:
        with self._lock:
            if not self._observation_ready:
                raise RuntimeError("reset() must complete before reading observations")
            self._refuse()
        return self._observe()

    def step(self, action) -> StepResult:
        target = self._targets(action.data)
        with command_guard(), self._lock:
            self._refuse()
            if self._route is not None:
                raise SafetyAbort(f"control is routed to {self._route}")
            if self._trajectory_session is not None:
                raise SafetyAbort(
                    "timed trajectory control owns this embodiment; stop it before step"
                )
            for group, positions in zip(self._groups, np.split(target, self._splits)):
                group.command(positions, self._period_s)
                self._command_deadlines[group.name] = (
                    time.monotonic() + self._hold_timeout_s
                )
        self._pacer.wait()
        return StepResult(self.get_observation())

    def route(self, source: str | None) -> None:
        if source is not None and source not in self.command_inputs:
            raise ValueError(f"unknown command input {source!r}")
        with command_guard(), self._lock:
            self._refuse()
            if self._trajectory_session is not None:
                raise SafetyAbort(
                    "timed trajectory control owns this embodiment; stop it before routing"
                )
            self._unroute()
            self._hold_groups()
            if source is not None:
                self._route = source
                self._input = self._ros.subscribe(
                    self.command_inputs[source], self._on_input
                )

    def begin_trajectory_control(self):
        with command_guard(), self._lock:
            self._refuse()
            if not self._observation_ready:
                raise RuntimeError("reset must complete before timed control")
            if self._trajectory_group is None:
                raise NotImplementedError(
                    "this embodiment does not support timed trajectories"
                )
            if self._route is not None or self._trajectory_session is not None:
                raise SafetyAbort("another command path owns this embodiment")
            self._trajectory_session = uuid.uuid4().hex
            self._trajectory_submission_id = None
            self._command_deadlines[self._trajectory_group.name] = (
                time.monotonic() + self._hold_timeout_s
            )
            return self._trajectory_session

    def _check_trajectory_session(self, session, *, allow_fault=False):
        if self._ros is None or session is None or session != self._trajectory_session:
            raise SafetyAbort("timed trajectory session is invalid or stopped")
        deadline = self._command_deadlines.get(self._trajectory_group.name, 0.0)
        if time.monotonic() >= deadline:
            try:
                self._hold_groups()
            finally:
                self._fault = (
                    self._fault or "command hold timeout; explicit stop required"
                )
            raise EmbodimentFault(self._fault)
        if not allow_fault:
            self._refuse()

    def renew_control_lease(self, session):
        with command_guard(), self._lock:
            self._check_trajectory_session(session)
            self._command_deadlines[self._trajectory_group.name] = (
                time.monotonic() + self._hold_timeout_s
            )

    def submit_trajectory(
        self, session, trajectory, *, start_delay_s, start_at_s=None, completion=None
    ):
        from ..core.motion import Trajectory

        if (
            not isinstance(trajectory, Trajectory)
            or trajectory.model_digest != self.model.digest
        ):
            raise ValueError("trajectory must identify this embodiment's model")
        if (
            not math.isfinite(start_delay_s)
            or start_delay_s < 0
            or (start_delay_s == 0 and start_at_s is None)
        ):
            raise ValueError("trajectory start delay must be finite and positive")
        coordinates = self.model.state_coordinates
        names = tuple(c.model_joint for c in coordinates)
        if set(trajectory.joints) != set(names):
            raise ValueError("trajectory must name every model joint exactly once")
        order = [trajectory.joints.index(name) for name in names]
        if completion is not None and (
            not isinstance(completion, TrajectoryCompletion)
            or len(completion.position_tolerance) != len(names)
        ):
            raise ValueError(
                "completion must specify a tolerance for every trajectory joint"
            )
        device_names = tuple(c.joint for c in coordinates)
        group = self._trajectory_group
        if group is None:
            raise NotImplementedError(
                "this embodiment does not support timed trajectories"
            )
        device_order = [device_names.index(name) for name in group.codec.joints]
        scales = np.array([c.scale for c in coordinates])
        offsets = np.array([c.offset for c in coordinates])
        positions = ((trajectory.positions[:, order] - offsets) / scales)[
            :, device_order
        ]
        derivatives = {
            key: None
            if getattr(trajectory, key) is None
            else (getattr(trajectory, key)[:, order] / scales)[:, device_order]
            for key in ("velocities", "accelerations")
        }
        if completion is not None:
            completion = replace(
                completion,
                **{
                    key: tuple(
                        (np.asarray(getattr(completion, key))[order] / np.abs(scales))[
                            device_order
                        ]
                    )
                    for key in ("position_tolerance", "velocity_tolerance")
                },
            )
        with command_guard(), self._lock:
            self._check_trajectory_session(session)
            if start_at_s is not None:
                if not math.isfinite(start_at_s):
                    raise ValueError("trajectory time origin must be finite")
                now = time.monotonic()
                elapsed = now - start_at_s - start_delay_s
                if not 0 <= elapsed < min(self._period_s, trajectory.duration):
                    raise ValueError(
                        "scheduled trajectory missed its submission window"
                    )
                expected = ((trajectory.sample(elapsed)[0][order] - offsets) / scales)[
                    device_order
                ]
                if np.any(
                    abs(expected - group.trajectory_reference(now))
                    > group.max_velocity * self._period_s + 1e-9
                ):
                    raise ValueError(
                        "scheduled trajectory start diverges from active reference or measured joints"
                    )
            submitted = group.submit_trajectory(
                positions,
                trajectory.times,
                start_delay_s=start_delay_s,
                start_at_s=start_at_s,
                completion=completion,
                **derivatives,
            )
            self._trajectory_submission_id = submitted.submission_id
            return submitted

    def trajectory_status(self, session):
        with self._lock:
            self._check_trajectory_session(session, allow_fault=True)
            if self._trajectory_submission_id is None:
                return None
            return self._trajectory_group.trajectory_status()

    def stop(self) -> None:
        if self._ros is None:
            return
        try:
            with self._lock:
                self._unroute()
                since_ns = self._ros.clock.now_ns()
                self._hold_groups()
            deadline = time.monotonic() + _STOP_TIMEOUT_S
            for group in self._groups:
                group.confirm_hold(since_ns, deadline)
        except Exception as error:
            message = f"stop unconfirmed: {error}"
            with self._lock:
                self._fault = message
            raise EmbodimentFault(message) from error
        with self._lock:
            self._fault = None

    def _hold_groups(self):
        self._trajectory_session = None
        self._trajectory_submission_id = None
        self._command_deadlines.clear()
        errors = []
        for group in self._groups:
            try:
                group.hold()
            except Exception as error:
                errors.append(f"{group.name}: {error}")
        if errors:
            self._fault = "hold unconfirmed: " + "; ".join(errors)
            raise EmbodimentFault(self._fault)

    def close(self) -> None:
        try:
            if self._trajectory_session is not None:
                self.stop()
        finally:
            self._disconnect()

    def _disconnect(self):
        self._observation_ready = False
        self._watchdog_exit.set()
        if self._watchdog is not None:
            self._watchdog.join(1)
            self._watchdog = None
        if self._ros is not None:
            self._ros.close()
            self._ros = None
        self._devices.release()

    def _connect(self):
        self._devices.acquire(self._device_ids)
        try:
            self._ros = Ros(
                f"lia_{self.info.name}_{uuid.uuid4().hex[:8]}",
                use_sim_time=self._use_sim_time,
            )
            for group in self._groups:
                group.open(self._ros, self._latch)
            for sensor in self._sensors.values():
                sensor.open(self._ros)
            self._pacer = Pacer(self._ros.clock, self.info.control_hz)
            self._await_parts()
            self._watchdog_exit.clear()
            self._watchdog = threading.Thread(
                target=self._watch_commands, daemon=True, name="command-hold-watchdog"
            )
            self._watchdog.start()
        except BaseException:
            self.close()
            raise

    def _parts(self):
        return (*self._groups, *self._sensors.values())

    def _watch_commands(self):
        while not self._watchdog_exit.wait(min(0.05, self._hold_timeout_s / 4)):
            with self._lock:
                expired = [
                    name
                    for name, deadline in self._command_deadlines.items()
                    if time.monotonic() >= deadline
                ]
                if not expired:
                    continue
                self._unroute()
                try:
                    self._hold_groups()
                except EmbodimentFault:
                    pass
                self._fault = (
                    self._fault
                    or "command hold timeout: "
                    + ", ".join(expired)
                    + "; hold requested, explicit stop required"
                )

    def _await_parts(self):
        deadline = time.monotonic() + self._startup_timeout_s
        while missing := [m for part in self._parts() if (m := part.missing())]:
            with command_guard(), self._lock:
                self._refuse()
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"{self.info.name} is not ready: missing {', '.join(missing)}"
                )
            time.sleep(0.02)

    def _targets(self, data) -> np.ndarray:
        target = np.asarray(data, dtype=float)
        if target.shape != self._lower.shape or not np.all(
            (self._lower <= target) & (target <= self._upper)
        ):
            raise ValueError(
                "action must hold one finite position within limits per joint"
            )
        return target

    def _refuse(self):
        if self._ros is None:
            raise RuntimeError("reset() must connect before control")
        if self._fault is not None:
            raise EmbodimentFault(self._fault)

    def _latch(self, message: str):
        with self._lock:
            self._fault = self._fault or message

    def _unroute(self):
        if self._input is not None:
            self._ros.node.destroy_subscription(self._input)
        self._route = self._input = None

    def _on_input(self, message):
        """Relay a routed JointState to every group whose joints it names in full."""
        values = dict(zip(message.name, message.position))
        with self._lock:
            if self._route is None or self._fault is not None:
                return
            for group in self._groups:
                if all(joint in values for joint in group.codec.joints):
                    positions = np.array(
                        [values[joint] for joint in group.codec.joints], dtype=float
                    )
                    if not np.all(
                        (group.codec.lower <= positions)
                        & (positions <= group.codec.upper)
                    ):
                        self._fault = f"input {self._route} sent a {group.name} target outside its limits"
                        try:
                            self._hold_groups()
                        except EmbodimentFault:
                            pass
                        return
                    group.command(positions, self._period_s)
                    self._command_deadlines[group.name] = (
                        time.monotonic() + self._hold_timeout_s
                    )

    def _observe(self) -> Observation:
        states = [group.state() for group in self._groups]
        stamp_ns = min(stamp for _, stamp in states)
        age_ns = self._ros.clock.now_ns() - stamp_ns
        if age_ns > self._max_state_age_ns:
            self._latch(f"state is {age_ns / 1e9:.3f} s old")
        with self._lock:
            self._refuse()
        images, times, metadata = {}, {}, {}
        state = {"joint_pos": np.concatenate([q for q, _ in states])}
        for key, sensor in self._sensors.items():
            try:
                values, metadata[key] = sensor.sample()
            except ValueError as error:
                self._latch(str(error))
                raise EmbodimentFault(str(error)) from error
            stamp = metadata[key]["stamp_ns"]
            if sensor.is_image:
                images[key], times[key] = values, stamp / 1e9
            else:
                state[key] = values
                stamp_ns = min(stamp_ns, stamp)
        return Observation(
            images=images,
            state=state,
            instruction=self._instruction,
            state_time=stamp_ns / 1e9,
            image_times=times,
            extra={"sensors": metadata, "clock_id": self._ros.clock.id},
        )

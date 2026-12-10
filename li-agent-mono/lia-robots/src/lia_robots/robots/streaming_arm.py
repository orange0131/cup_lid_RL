"""Single-arm streaming impedance with acknowledged holds and timed sampling."""

from dataclasses import replace
import math
import time
import uuid

import numpy as np

from ..core.motion import Trajectory
from ..core.trajectory_execution import TrajectoryStatus
from .impedance_controller import ImpedanceController
from .parts import Joints, _wait


class StreamingArm(ImpedanceController, Joints):
    def __init__(
        self, name, codec, state_topic, action, max_velocity, *, hold_tolerance=0
    ):
        super().__init__(name, codec, state_topic, hold_tolerance=hold_tolerance)
        self.max_velocity = max_velocity
        self.namespace, self.previous_controller, _ = action.rsplit("/", 2)
        self.controller = "left_streaming_controller"
        self.endpoint = self.namespace + "/" + self.controller
        self.switched = False
        self._status = None
        self._mode = "hold"
        self._control_id = self._sequence = 0
        self._pending = self._request = None
        self._target_sequence = 0
        self._finish_target = self._target_holding = False
        self._trajectory = self._latest_status = None
        self._trajectory_sequence = None
        self._completion = None

    def open(self, ros, fault, *, activate=True):
        from lia_interfaces.msg import ArmCommand, ArmControlState, ArmGoal
        from lia_interfaces.srv import SetArmHold
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

        super().open(ros, fault)
        self._publisher = ros.node.create_publisher(
            ArmCommand, self.endpoint + "/stream_command", 1
        )
        self._goal_publisher = ros.node.create_publisher(
            ArmGoal, self.endpoint + "/joint_goal", 1
        )
        self._client = ros.node.create_client(SetArmHold, self.endpoint + "/set_hold")
        self._callbacks = MutuallyExclusiveCallbackGroup()
        ros.node.create_subscription(
            ArmControlState,
            self.endpoint + "/stream_state",
            self._on_status,
            1,
            callback_group=self._callbacks,
        )
        ros.node.create_timer(0.01, self._tick, callback_group=self._callbacks)
        self.prepare_controller(activate=activate)

    def missing(self):
        return super().missing() or (
            None
            if self._client.service_is_ready() and self._status is not None
            else f"{self.name} streaming controller"
        )

    def _fresh_status(self):
        s = self._status
        if s is None or not s.valid:
            raise RuntimeError("streaming controller status unavailable")
        stamp = s.header.stamp.sec * 10**9 + s.header.stamp.nanosec
        if not 0 <= self._ros.clock.now_ns() - stamp <= 200_000_000:
            raise RuntimeError("streaming controller status stale")
        return s

    def _on_status(self, message):
        vectors = (
            message.reference_position,
            message.reference_velocity,
            message.position,
            message.velocity,
            message.effort,
        )
        if tuple(message.joint_names) != tuple(self.codec.joints) or any(
            len(v) != len(self.codec.joints) or not np.isfinite(v).all()
            for v in vectors
        ):
            with self._condition:
                self._trajectory = self._pending = None
                self._mode = "fault"
                if self._latest_status is not None:
                    self._latest_status = replace(
                        self._latest_status,
                        phase="failed",
                        detail="invalid streaming feedback",
                    )
            self._fault("invalid streaming controller feedback")
            return
        error = None
        with self._condition:
            self._status = message
            self._status_received_at = time.monotonic()
            if message.control_id == self._control_id:
                if not message.valid:
                    error = "invalid streaming controller state"
                elif self._mode == "starting" and not message.holding:
                    self._mode = "running"
                    if self._pending is not None:
                        self._publish(*self._pending)
                        self._pending = None
                elif self._mode == "running" and message.holding:
                    error = "streaming controller entered hold unexpectedly"
                if self._mode == "running" and not message.holding:
                    if (
                        self._trajectory_sequence is not None
                        and message.command_sequence >= self._trajectory_sequence
                    ):
                        if self._latest_status.phase == "submitted":
                            self._latest_status = replace(
                                self._latest_status,
                                phase="accepted",
                                accepted_at_s=time.monotonic(),
                            )
                    if (
                        self._finish_target
                        and message.command_sequence >= self._target_sequence
                        and self._target_sequence > 0
                        and np.max(
                            np.abs(np.asarray(message.reference_position) - self.target)
                        )
                        < 1e-6
                        and np.max(np.abs(np.asarray(message.position) - self.target))
                        < 0.02
                        and np.max(np.abs(message.velocity)) < 0.02
                    ):
                        self._finish_target = False
                        self._target_holding = True
                        self._set_hold(True)
            elif self._mode == "running" and message.control_id > self._control_id:
                error = "streaming control identity changed unexpectedly"
            if error:
                self._mode = "fault"
                self._trajectory = None
                if self._latest_status is not None:
                    self._latest_status = replace(
                        self._latest_status, phase="failed", detail=error
                    )
            self._condition.notify_all()
        if error:
            self._fault(error)

    def _set_hold(self, hold):
        from lia_interfaces.srv import SetArmHold

        self._control_id = max(
            time.time_ns(),
            self._control_id + 1,
            1 if self._status is None else self._status.control_id + 1,
        )
        self._mode = "hold" if hold else "starting"
        self._mode_since = time.monotonic()
        self._sequence = 0
        request_id = self._control_id
        self._request = self._client.call_async(
            SetArmHold.Request(control_id=request_id, hold=hold)
        )

        def completed(future):
            if request_id == self._control_id and (
                future.exception() or not future.result().accepted
            ):
                with self._condition:
                    self._mode = "fault"
                    self._trajectory = None
                self._fault("streaming hold/resume request rejected")

        self._request.add_done_callback(completed)

    def _publish(self, positions, velocity_limit=0.0):
        from lia_interfaces.msg import ArmCommand, ArmGoal

        self._sequence += 1
        msg = ArmCommand(
            control_id=self._control_id,
            sequence=self._sequence,
            joint_names=list(self.codec.joints),
            positions=positions.tolist(),
        )
        msg.header.stamp = self._ros.node.get_clock().now().to_msg()
        if velocity_limit:
            self._goal_publisher.publish(
                ArmGoal(target=msg, velocity_limit=velocity_limit)
            )
        else:
            self._publisher.publish(msg)
        self._target_sequence = self._sequence
        if self._trajectory is not None and self._trajectory_sequence is None:
            self._trajectory_sequence = self._sequence

    def _send(self, target, velocity_limit=0.0):
        self._fresh_status()
        if self._mode == "fault":
            raise RuntimeError("streaming requires stop/reset after controller hold")
        if self._mode == "hold":
            self._set_hold(False)
        if self._mode == "starting":
            if time.monotonic() - self._mode_since > 0.2:
                raise TimeoutError("streaming resume acknowledgement timed out")
            self._pending = target.copy(), velocity_limit
        else:
            self._publish(target, velocity_limit)

    def command(self, positions, period_s):
        self.command_target(positions, period_s)

    def command_target(self, positions, period_s, *, hold=False, velocity_limit=None):
        target = self._bounds.check(positions)
        if not math.isfinite(period_s) or period_s <= 0:
            raise ValueError("streaming command period must be finite and positive")
        if velocity_limit is not None:
            if (
                hold
                or not math.isfinite(velocity_limit)
                or not 0 < velocity_limit <= self.max_velocity
            ):
                raise ValueError("invalid bounded joint goal velocity limit or hold")
            if not self._goal_publisher.get_subscription_count():
                raise RuntimeError(
                    "streaming controller has no bounded joint goal interface; "
                    "restart hardware with the rebuilt controller"
                )
        elif (
            np.max(np.abs(target - self.state()[0]))
            > self.max_velocity * period_s + 1e-9
        ):
            raise ValueError(
                "streaming target exceeds the per-period displacement limit"
            )
        with self._condition:
            self._trajectory = self._latest_status = None
            self._trajectory_sequence = None
            self._target_sequence = 0
            self.target = target.copy()
            self._finish_target, self._target_holding = hold, False
            self._send(target, velocity_limit or 0.0)

    def target_feedback(self):
        with self._condition:
            s = self._fresh_status()
            return dict(
                reference_position=list(s.reference_position),
                reference_velocity=list(s.reference_velocity),
                position=list(s.position),
                velocity=list(s.velocity),
                effort=list(s.effort),
                control_id=s.control_id,
                command_sequence=s.command_sequence,
                state_time_ns=s.header.stamp.sec * 10**9 + s.header.stamp.nanosec,
            )

    def applied(self):
        with self._condition:
            s = self._fresh_status()
            if s.control_id != self._control_id:
                return False
            if self._target_holding:
                return s.holding and np.max(np.abs(s.velocity)) < 0.02
            return (
                not self._finish_target
                and self._mode == "running"
                and not s.holding
                and self._target_sequence > 0
                and s.command_sequence >= self._target_sequence
            )

    def hold(self):
        with self._condition:
            self._trajectory = self._pending = None
            self._trajectory_sequence = None
            self._finish_target = self._target_holding = False
            if self._latest_status is not None and self._latest_status.phase in (
                "submitted",
                "accepted",
            ):
                self._latest_status = replace(self._latest_status, phase="cancelled")
            self._set_hold(True)

    def hold_ready(self):
        with self._condition:
            s = self._status
            return (
                s is not None
                and s.valid
                and s.control_id == self._control_id
                and s.holding
                and np.max(np.abs(s.velocity)) <= 0.02
                and time.monotonic() - self._status_received_at < 0.1
            )

    def confirm_hold(self, since_ns, deadline):
        response = _wait(self._request, deadline)
        if not response.accepted:
            raise RuntimeError(f"streaming hold rejected: {response.message}")
        with self._condition:

            def confirmed():
                s = self._status
                return (
                    s is not None
                    and s.valid
                    and s.holding
                    and s.control_id == self._control_id
                    and s.header.stamp.sec * 10**9 + s.header.stamp.nanosec >= since_ns
                    and np.max(np.abs(s.velocity)) <= 0.02
                )

            if not self._condition.wait_for(
                confirmed, max(0.0, deadline - time.monotonic())
            ):
                raise TimeoutError("streaming hold was not applied/settled")
        super().confirm_hold(since_ns, deadline)

    def submit_trajectory(
        self,
        positions,
        times,
        *,
        start_delay_s,
        velocities=None,
        accelerations=None,
        start_at_s=None,
        completion=None,
    ):
        trajectory = Trajectory(
            tuple(self.codec.joints),
            times,
            positions,
            "device",
            velocities=velocities,
            accelerations=accelerations,
        )
        low, high = trajectory.bounds()
        self._bounds.check(low)
        self._bounds.check(high)
        if any(
            np.any(np.abs(v) > self.max_velocity + 1e-9) for v in trajectory.bounds(1)
        ):
            raise ValueError("timed trajectory exceeds max_velocity; no retiming")
        now = time.monotonic()
        origin = (now if start_at_s is None else start_at_s) + start_delay_s
        measured = self.state()[0].copy()
        if start_at_s is None and np.any(
            np.abs(trajectory.positions[0] - measured)
            > self.max_velocity * start_delay_s + 1e-9
        ):
            raise ValueError("trajectory start exceeds max_velocity")
        with self._condition:
            self._finish_target = self._target_holding = False
            self._trajectory = trajectory, origin, now, measured
            self._completion = completion
            self._trajectory_sequence = None
            self._latest_status = TrajectoryStatus(uuid.uuid4().hex, "submitted", now)
            try:
                self._sample(now)
            except Exception:
                self._trajectory = self._pending = None
                self._latest_status = None
                raise
            return self._latest_status

    def trajectory_status(self):
        with self._condition:
            return self._latest_status

    def trajectory_reference(self, at_s):
        with self._condition:
            if (
                self._trajectory is not None
                and self._latest_status is not None
                and self._latest_status.phase in ("accepted", "succeeded")
            ):
                trajectory, origin, submitted, measured = self._trajectory
                if at_s < origin:
                    alpha = np.clip((at_s - submitted) / (origin - submitted), 0, 1)
                    return measured + alpha * (trajectory.positions[0] - measured)
                return trajectory.sample(at_s - origin)[0]
            return self.state()[0]

    def _sample(self, now):
        trajectory, origin, submitted, measured = self._trajectory
        elapsed = now - origin
        if elapsed < 0:
            alpha = np.clip((now - submitted) / (origin - submitted), 0, 1)
            target = measured + alpha * (trajectory.positions[0] - measured)
        else:
            target = trajectory.sample(elapsed)[0]
        self.target = self._bounds.check(target)
        self._send(self.target)
        if elapsed >= trajectory.duration and self._latest_status.phase == "accepted":
            s = self._fresh_status()
            completion = self._completion
            position_tolerance = (
                0.005
                if completion is None
                else np.asarray(completion.position_tolerance)
            )
            velocity_tolerance = (
                0.02
                if completion is None
                else np.asarray(completion.velocity_tolerance)
            )
            timeout_s = 2.0 if completion is None else completion.timeout_s
            position_error = np.abs(np.asarray(s.position) - trajectory.positions[-1])
            if (
                s.control_id == self._control_id
                and not s.holding
                and np.max(
                    np.abs(np.asarray(s.reference_position) - trajectory.positions[-1])
                )
                < 1e-6
                and np.all(position_error <= position_tolerance)
                and np.all(np.abs(s.velocity) <= velocity_tolerance)
            ):
                self._latest_status = replace(self._latest_status, phase="succeeded")
            elif elapsed > trajectory.duration + timeout_s:
                signed_error = trajectory.positions[-1] - np.asarray(s.position)
                reference_error = (
                    np.asarray(s.reference_position) - trajectory.positions[-1]
                )
                limiting = int(np.argmax(position_error / position_tolerance))
                static_bias = (
                    (position_error > position_tolerance)
                    & (np.abs(s.velocity) <= velocity_tolerance)
                    & (np.abs(reference_error) < 1e-6)
                    & (np.abs(s.reference_velocity) <= velocity_tolerance)
                )
                raise TimeoutError(
                    "streaming trajectory did not settle: "
                    f"position_error={position_error.tolist()}, "
                    f"position_tolerance={np.broadcast_to(position_tolerance, position_error.shape).tolist()}, "
                    f"velocity={list(s.velocity)}, "
                    f"velocity_tolerance={np.broadcast_to(velocity_tolerance, position_error.shape).tolist()}, "
                    f"settle_timeout_s={timeout_s:g}, "
                    f"limiting_joint={self.codec.joints[limiting]}, "
                    f"signed_position_error={signed_error.tolist()}, "
                    f"controller_reference_error={reference_error.tolist()}, "
                    f"controller_reference_velocity={list(s.reference_velocity)}, "
                    f"effort={list(s.effort)}, "
                    f"static_bias_joints={[name for name, biased in zip(self.codec.joints, static_bias) if biased]}"
                )

    def _tick(self):
        error = None
        with self._condition:
            if self._trajectory is None:
                return
            try:
                self._sample(time.monotonic())
            except Exception as exc:
                error = str(exc)
                self._trajectory = self._pending = None
                self._latest_status = replace(
                    self._latest_status, phase="failed", detail=error
                )
                self._set_hold(True)
                self._mode = "fault"
        if error:
            self._fault(error)

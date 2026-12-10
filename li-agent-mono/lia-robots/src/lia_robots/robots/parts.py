"""Parts of a ROS embodiment: joint groups and cameras, each owning its subscriptions, state and commands.

A part reports problems through the `fault` callback it is opened with; it never blocks while commanding.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import replace
import logging
import threading
import time
import uuid

import numpy as np

from ..core.ros import Ros
from ..core.limits import JointBounds
from ..core.trajectory_execution import TrajectoryStatus
from .devices import Codec, check_g20_info
from .sensors import ImageSensor as Camera

Fault = Callable[[str], None]


class Joints(ABC):
    """A group of joints whose state arrives as JointState; subclasses decide how targets reach the device.

    `max_velocity` in rad/s bounds how fast commanded targets are approached, or is None when the device decides.
    """

    max_velocity: float | None = None

    def __init__(
        self, name: str, codec: Codec, state_topic: str, *, hold_tolerance=0.0
    ):
        self.name, self.codec, self.state_topic = name, codec, state_topic
        self._bounds = JointBounds(
            codec.joints, codec.lower, codec.upper, tolerance=hold_tolerance
        )
        self._condition = threading.Condition()
        self._positions: np.ndarray | None = None
        self._stamp_ns = -1

    def open(self, ros: Ros, fault: Fault) -> None:
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState

        self._ros, self._fault = ros, fault
        ros.node.create_subscription(
            JointState, self.state_topic, self._on_state, qos_profile_sensor_data
        )

    def missing(self) -> str | None:
        return f"{self.name} state" if self._positions is None else None

    def forget(self) -> None:
        """Drop the last state, so `missing()` reports this group until a new one arrives."""
        with self._condition:
            self._positions, self._stamp_ns = None, -1

    def state(self) -> tuple[np.ndarray, int]:
        with self._condition:
            return self._positions, self._stamp_ns

    def trajectory_reference(self, at_s):
        """Use measured joints unless an accepted trajectory supplies a reference."""
        return self.state()[0]

    @abstractmethod
    def command(self, positions: np.ndarray, period_s: float) -> None:
        """Send a target without waiting; `period_s` is the shortest time to reach it."""

    def hold(self) -> None:
        self.command(self._hold_target(), 0.0)

    def _hold_target(self):
        target, changes = self._bounds.normalize(self.state()[0])
        for change in changes:
            logging.getLogger(__name__).warning(
                "Hold adjustment %s: measured=%g command=%g %s",
                change.joint,
                change.measured,
                change.corrected,
                self.codec.unit,
            )
        return target

    def confirm_hold(self, since_ns: int, deadline: float) -> None:
        """Return once state newer than `since_ns` shows the hold took effect."""
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._stamp_ns >= since_ns,
                max(0.0, deadline - time.monotonic()),
            ):
                raise TimeoutError(f"{self.name} sent no state newer than the stop")

    def _on_state(self, message):
        try:
            positions = self.codec.decode(message)
            if not np.all(np.isfinite(positions)):
                raise ValueError("non-finite joint positions")
            stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            if stamp <= 0:
                raise ValueError("state lacks a source timestamp")
        except ValueError as error:
            self._fault(f"{self.name} state: {error}")
            return
        with self._condition:
            self._positions, self._stamp_ns = positions, stamp
            self._condition.notify_all()


class TrajectoryArm(Joints):
    """Follows single-point FollowJointTrajectory goals, timed so no joint exceeds `max_velocity` rad/s.

    Each goal replaces the last; only the latest one's rejection or failure is a fault.
    """

    _HOLD_S = 0.1

    def __init__(
        self,
        name: str,
        codec: Codec,
        state_topic: str,
        action: str,
        max_velocity: float,
        *,
        hold_tolerance=0.0,
    ):
        super().__init__(name, codec, state_topic, hold_tolerance=hold_tolerance)
        self.action, self.max_velocity = action, max_velocity
        self._latest = None
        self._latest_status = None
        self._pending_goals = {}

    def open(self, ros, fault):
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient

        super().open(ros, fault)
        self._client = ActionClient(ros.node, FollowJointTrajectory, self.action)

    def missing(self):
        return super().missing() or (
            None if self._client.server_is_ready() else f"{self.name} controller"
        )

    def command(self, positions, period_s):
        travel_s = (
            float(np.max(np.abs(positions - self.state()[0]))) / self.max_velocity
        )
        self._send(positions, max(period_s, travel_s), settle=False)

    def hold(self):
        target = self._hold_target()
        travel_s = float(np.max(np.abs(target - self.state()[0]))) / self.max_velocity
        self._send(target, max(self._HOLD_S, travel_s), settle=True)

    def confirm_hold(self, since_ns, deadline):
        request = self._latest
        with self._condition:
            previous = [
                (goal, result)
                for goal, result in self._pending_goals.items()
                if goal is not request
            ]
        resubmit = False
        for goal, result in previous:
            handle = _wait(goal, deadline)
            if handle.accepted:
                resubmit = resubmit or result is None
                result = result or handle.get_result_async()
                if not result.done():
                    resubmit = True
                    _wait(handle.cancel_goal_async(), deadline)
                _wait(result, deadline)
        if resubmit:
            self.hold()
            request = self._latest
        handle = _wait(request, deadline)
        if not handle.accepted:
            raise RuntimeError(f"{self.name} rejected the hold")
        _check_result(self.name, _wait(handle.get_result_async(), deadline))
        super().confirm_hold(since_ns, deadline)

    def _send(self, positions, duration_s, *, settle):
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        positions = self._bounds.check(positions)
        point = JointTrajectoryPoint(
            positions=positions.tolist(),
            velocities=[0.0] * len(positions) if settle else [],
        )
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(
            round(duration_s * 1e9), 10**9
        )
        trajectory = JointTrajectory(
            joint_names=list(self.codec.joints), points=[point]
        )
        self._dispatch(trajectory)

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
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        positions = np.asarray([self._bounds.check(row) for row in positions])
        times = np.asarray(times, dtype=float) + start_delay_s
        stamps = np.rint(times * 1e9).astype(np.int64)
        if (stamps[0] < 0 or (stamps[0] == 0 and start_at_s is None)) or np.any(
            np.diff(stamps) <= 0
        ):
            raise ValueError(
                "trajectory times must remain positive and increasing at nanosecond resolution"
            )
        measured = self.state()[0]
        if start_at_s is None:
            speeds = (
                np.abs(np.diff(np.vstack([measured, positions]), axis=0))
                / np.diff(np.r_[0.0, times])[:, None]
            )
        else:
            speeds = np.abs(np.diff(positions, axis=0)) / np.diff(times)[:, None]
        if np.any(speeds > self.max_velocity + 1e-9) or (
            velocities is not None
            and np.any(np.abs(velocities) > self.max_velocity + 1e-9)
        ):
            raise ValueError(
                "timed trajectory exceeds max_velocity; lower speed_scale instead of retiming"
            )
        points = []
        for index, (stamp, row) in enumerate(zip(stamps, positions, strict=True)):
            point = JointTrajectoryPoint(positions=row.tolist())
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(
                int(stamp), 10**9
            )
            if velocities is not None:
                point.velocities = velocities[index].tolist()
            if accelerations is not None:
                point.accelerations = accelerations[index].tolist()
            points.append(point)
        trajectory = JointTrajectory(joint_names=list(self.codec.joints), points=points)
        if start_at_s is not None:
            origin_ns = self._ros.clock.now_ns() + round(
                (start_at_s - time.monotonic()) * 1e9
            )
            trajectory.header.stamp.sec, trajectory.header.stamp.nanosec = divmod(
                origin_ns, 10**9
            )
        return self._dispatch(
            trajectory, submission_id=uuid.uuid4().hex, completion=completion
        )

    def trajectory_status(self):
        with self._condition:
            return self._latest_status

    def _dispatch(self, trajectory, submission_id=None, *, completion=None):
        from control_msgs.action import FollowJointTrajectory
        from control_msgs.msg import JointTolerance

        goal = FollowJointTrajectory.Goal(trajectory=trajectory)
        if completion is not None:
            goal.goal_tolerance = [
                JointTolerance(name=name, position=position, velocity=velocity)
                for name, position, velocity in zip(
                    self.codec.joints,
                    completion.position_tolerance,
                    completion.velocity_tolerance,
                    strict=True,
                )
            ]
            goal.goal_time_tolerance.sec, goal.goal_time_tolerance.nanosec = divmod(
                round(completion.timeout_s * 1e9), 10**9
            )
        with self._condition:
            status = (
                TrajectoryStatus(submission_id, "submitted", time.monotonic())
                if submission_id is not None
                else None
            )
            self._latest = request = self._client.send_goal_async(goal)
            self._latest_status = status
            self._pending_goals[request] = None
        request.add_done_callback(self._on_goal)
        return status

    def _on_goal(self, request):
        fault = None
        with self._condition:
            latest = request is self._latest
            if latest:
                if request.exception() is not None:
                    phase = "unknown"
                    fault = f"{self.name} goal was not delivered: {request.exception()}"
                elif not request.result().accepted:
                    phase = "rejected"
                    fault = f"{self.name} controller rejected a goal"
                else:
                    phase = "accepted"
                if self._latest_status is not None:
                    self._latest_status = replace(
                        self._latest_status,
                        phase=phase,
                        detail=fault,
                        accepted_at_s=time.monotonic() if phase == "accepted" else None,
                    )
        if not latest:
            if request.exception() is None and request.result().accepted:
                request.result().cancel_goal_async()
        if latest and fault is not None:
            self._fault(fault)
        if request.exception() is None and request.result().accepted:
            result = request.result().get_result_async()
            with self._condition:
                self._pending_goals[request] = result
            result.add_done_callback(lambda done: self._on_result(request, done))
        elif request.exception() is None:
            with self._condition:
                self._pending_goals.pop(request, None)

    def _on_result(self, request, done):
        fault = None
        with self._condition:
            if done.exception() is None:
                self._pending_goals.pop(request, None)
            if request is not self._latest:
                return
            try:
                _check_result(self.name, done.result())
            except Exception as error:
                fault = str(error)
            if self._latest_status is not None:
                phase = "succeeded" if fault is None else "failed"
                if done.exception() is not None:
                    phase = "unknown"
                elif done.result().status == 5:
                    phase = "cancelled"
                self._latest_status = replace(
                    self._latest_status, phase=phase, detail=fault
                )
        if fault is not None:
            self._fault(fault)


class PositionHand(Joints):
    """Publishes JointState targets; its driver acknowledges nothing, so only state confirms a hold."""

    def __init__(
        self,
        name: str,
        codec: Codec,
        state_topic: str,
        command_topic: str,
        *,
        hold_tolerance=0.0,
    ):
        super().__init__(name, codec, state_topic, hold_tolerance=hold_tolerance)
        self.command_topic = command_topic

    def open(self, ros, fault):
        from sensor_msgs.msg import JointState

        super().open(ros, fault)
        self._publisher = ros.node.create_publisher(JointState, self.command_topic, 10)

    def missing(self):
        return super().missing() or (
            None
            if self._publisher.get_subscription_count()
            else f"{self.name} command subscriber"
        )

    def command(self, positions, period_s):
        positions = self._bounds.check(positions)
        self._publisher.publish(
            self.codec.encode(positions, self._ros.node.get_clock().now().to_msg())
        )


class G20Hand(PositionHand):
    """A PositionHand whose driver also reports health on a std_msgs/String info topic."""

    def __init__(
        self,
        name,
        codec,
        state_topic,
        command_topic,
        info_topic: str,
        *,
        hold_tolerance=0.0,
    ):
        super().__init__(
            name, codec, state_topic, command_topic, hold_tolerance=hold_tolerance
        )
        self.info_topic = info_topic
        self._healthy = False

    def open(self, ros, fault):
        from std_msgs.msg import String

        super().open(ros, fault)
        ros.node.create_subscription(String, self.info_topic, self._on_info, 10)

    def missing(self):
        return super().missing() or (None if self._healthy else f"{self.name} info")

    def _on_info(self, message):
        try:
            check_g20_info(message.data)
            self._healthy = True
        except ValueError as error:
            self._healthy = False
            self._fault(f"{self.name}: {error}")


def _wait(future, deadline: float):
    done = threading.Event()
    future.add_done_callback(lambda _: done.set())
    if not done.wait(max(0.0, deadline - time.monotonic())):
        raise TimeoutError("the controller did not answer in time")
    return future.result()


def _check_result(name: str, response) -> None:
    from action_msgs.msg import GoalStatus

    if (
        response.status != GoalStatus.STATUS_SUCCEEDED
        or response.result.error_code != 0
    ):
        raise RuntimeError(
            f"{name} trajectory ended with status {response.status}: "
            f"{response.result.error_string or 'no error string'}"
        )

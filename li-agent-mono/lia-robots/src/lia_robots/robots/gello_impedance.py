"""ROS joint-target streaming into the GELLO joint-impedance controller."""

import time

import numpy as np
from inspect_robots.errors import SafetyAbort

from ..core.control import command_guard
from .parts import Joints
from .ros_embodiment import RosEmbodiment
from .impedance_controller import ImpedanceController


class GelloImpedanceArm(ImpedanceController, Joints):
    def __init__(
        self, name, codec, state_topic, action, max_velocity, *, hold_tolerance=0
    ):
        super().__init__(name, codec, state_topic, hold_tolerance=hold_tolerance)
        self.max_velocity = max_velocity
        self.previous_controller = action.rsplit("/", 2)[1]
        self.namespace = action.rsplit("/", 2)[0]
        self.controller = "left_gello_controller"
        self.endpoint = self.namespace + "/" + self.controller
        self.feedback = None
        self.switched = False
        self.target = None
        self.sent_ns = 0

    def open(self, ros, fault, *, activate=True):
        from control_msgs.msg import JointTrajectoryControllerState
        from trajectory_msgs.msg import JointTrajectoryPoint

        super().open(ros, fault)
        self._publisher = ros.node.create_publisher(
            JointTrajectoryPoint, self.endpoint + "/command", 1
        )
        ros.node.create_subscription(
            JointTrajectoryControllerState,
            self.endpoint + "/controller_state",
            self._on_feedback,
            1,
        )
        self.prepare_controller(activate=activate)

    def _on_feedback(self, message):
        if tuple(message.joint_names) != tuple(self.codec.joints) or any(
            len(v) != 7
            for v in (
                message.reference.positions,
                message.feedback.positions,
                message.feedback.velocities,
            )
        ):
            self._fault("invalid GELLO controller feedback")
            return
        if not np.isfinite(
            [
                message.reference.positions,
                message.feedback.positions,
                message.feedback.velocities,
            ]
        ).all():
            self._fault("non-finite GELLO controller feedback")
            return
        with self._condition:
            self.feedback = message
            self._condition.notify_all()

    def missing(self):
        return super().missing() or (
            None
            if self.feedback is not None and self._publisher.get_subscription_count()
            else "GELLO controller feedback/command subscriber"
        )

    def command(self, positions, period_s):
        from trajectory_msgs.msg import JointTrajectoryPoint

        target = self._bounds.check(positions)
        if (
            np.max(np.abs(target - self.state()[0]))
            > self.max_velocity * period_s + 1e-9
        ):
            raise ValueError("GELLO target exceeds the per-period displacement limit")
        self.target = target.copy()
        self.sent_ns = self._ros.clock.now_ns()
        self._publisher.publish(JointTrajectoryPoint(positions=target.tolist()))

    def command_target(self, positions, period_s, *, hold=False):
        self.command(positions, period_s)

    def hold(self):
        self.command(self._hold_target(), 1.0)

    def applied(self):
        with self._condition:
            message = self.feedback
            if message is None:
                return False
            stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            if not 0 <= self._ros.clock.now_ns() - stamp <= 100_000_000:
                raise RuntimeError("GELLO controller feedback is stale")
            return stamp > self.sent_ns and np.allclose(
                message.reference.positions, self.target, rtol=0, atol=1e-9
            )

    def confirm_hold(self, since_ns, deadline):
        with self._condition:
            stable = 0
            previous_stamp = -1
            while time.monotonic() < deadline:
                if self.applied():
                    m = self.feedback
                    stamp = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
                    if stamp != previous_stamp:
                        still = np.max(np.abs(np.asarray(m.feedback.velocities))) < 0.02
                        close = (
                            np.max(
                                np.abs(np.asarray(m.feedback.positions) - self.target)
                            )
                            < 0.02
                        )
                        stable = stable + 1 if still and close else 0
                        previous_stamp = stamp
                        if stable >= 2:
                            return
                self._condition.wait(min(0.02, max(0, deadline - time.monotonic())))
        raise TimeoutError("GELLO hold was not acknowledged and settled")


class GelloImpedanceEmbodiment(RosEmbodiment):
    def submit_joint_target(self, target, *, hold=False, velocity_limit=None):
        with command_guard(), self._lock:
            self._refuse()
            if not self._observation_ready:
                raise RuntimeError("reset must complete before GELLO control")
            if self._trajectory_session is not None:
                raise SafetyAbort("timed trajectory control owns the command path")
            group = self._groups[0]
            group.command_target(
                self._targets(target),
                self._period_s,
                hold=hold,
                **(
                    {} if velocity_limit is None else {"velocity_limit": velocity_limit}
                ),
            )
            if hold:
                self._command_deadlines.clear()
            else:
                self._command_deadlines[group.name] = (
                    time.monotonic() + self._hold_timeout_s
                )

    def joint_target_feedback(self):
        with self._lock:
            self._refuse()
            return self._groups[0].target_feedback()

    def joint_target_applied(self):
        with self._lock:
            self._refuse()
            return self._groups[0].applied()

    def renew_joint_target(self):
        with command_guard(), self._lock:
            self._refuse()
            if not self._observation_ready:
                raise RuntimeError("reset must complete before GELLO control")
            if self._trajectory_session is not None:
                raise SafetyAbort("timed trajectory control owns the command path")
            renew = getattr(self._groups[0], "renew_operator_hold", None)
            return False if renew is None else renew()

    def close(self):
        try:
            if self._ros is not None and self._groups[0].switched:
                self.stop()
                self._groups[0].restore()
        finally:
            self._disconnect()

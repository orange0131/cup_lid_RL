"""One timed control group for an existing arm backend and a position hand."""

from dataclasses import replace
import threading
import time

import numpy as np

from ..core.motion import Trajectory
from .devices import NamedJoints
from .parts import Joints


class ArmHand(Joints):
    def __init__(self, arm, hand):
        joints = arm.codec.joints + hand.codec.joints
        codec = NamedJoints(
            joints,
            joints,
            zip(
                np.r_[arm.codec.lower, hand.codec.lower],
                np.r_[arm.codec.upper, hand.codec.upper],
                strict=True,
            ),
        )
        super().__init__("left_arm_hand", codec, "")
        self.arm, self.hand = arm, hand
        self.max_velocity = arm.max_velocity
        self._hand_sent_ns = 0
        self._operator_hold_hand = None
        self._timed = self._hold_hand = None
        self._guard = threading.RLock()

    @property
    def switched(self):
        return getattr(self.arm, "switched", False)

    def restore(self):
        self.arm.restore()

    @property
    def mode(self):
        return self.arm.mode

    @property
    def transition(self):
        return self.arm.transition or (
            "hand" if getattr(self, "_hand_switching", False) else None
        )

    def request_mode(self, mode):
        with self._guard:
            self._operator_hold_hand = None
            self._timed = None
            self._hold_hand = self.hand._hold_target().copy()
            self.hand.hold()
            self._hand_handoff_ns = self.hand._ros.clock.now_ns()
            self._hand_switching = True
            self.arm.request_mode(mode)

    def poll_mode(self):
        ready = self.arm.poll_mode()
        position, stamp = self.hand.state()
        complete = (
            ready
            and stamp >= self._hand_handoff_ns
            and np.max(abs(position - self._hold_hand)) <= 0.01
        )
        if complete:
            self._hand_switching = False
        return complete

    def restore_policy(self):
        self.arm.restore_policy()

    def command_target(self, positions, period_s, *, hold=False, velocity_limit=None):
        target = self._bounds.check(positions)
        with self._guard:
            if (
                np.max(abs(target[7:] - self.hand.state()[0]))
                > self.max_velocity * period_s + 1e-9
            ):
                raise ValueError(
                    "hand target exceeds the per-period displacement limit"
                )
            self._timed = None
            self._operator_hold_hand = None
            self.arm.command_target(
                target[:7],
                period_s,
                hold=hold,
                **(
                    {} if velocity_limit is None else {"velocity_limit": velocity_limit}
                ),
            )
            self._hand_sent_ns = self.hand._ros.clock.now_ns()
            self.hand.command(target[7:], period_s)
            if hold:
                self._operator_hold_hand = target[7:].copy()

    def target_feedback(self):
        return self.arm.target_feedback()

    def renew_operator_hold(self):
        with self._guard:
            if self._operator_hold_hand is None:
                return False
            self._check_operator_feedback()
            if np.max(abs(self.hand.state()[0] - self._operator_hold_hand)) > 0.02:
                raise RuntimeError("operator hand hold drifted beyond tolerance")
            self.hand.command(self._operator_hold_hand, 0.0)
            return True

    def _check_operator_feedback(self):
        _, stamp = self.hand.state()
        age = self.hand._ros.clock.now_ns() - stamp
        if not 0 <= age <= 100_000_000:
            raise RuntimeError(
                "Sharpa feedback is stale during operator control: "
                f"age_ms={age / 1e6:.3f}, max_age_ms=100, "
                f"state_stamp_ns={stamp}, command_stamp_ns={self._hand_sent_ns}"
            )
        return stamp

    def applied(self):
        if not self._hand_sent_ns:
            return False
        stamp = self._check_operator_feedback()
        return self.arm.applied() and stamp > self._hand_sent_ns

    def open(self, ros, fault):
        self._fault = fault
        self.arm.open(ros, fault)
        self.hand.open(ros, fault)
        ros.node.create_timer(0.01, self._tick)

    def missing(self):
        return self.arm.missing() or self.hand.missing()

    def forget(self):
        self.arm.forget()
        self.hand.forget()

    def state(self):
        arm, arm_stamp = self.arm.state()
        hand, hand_stamp = self.hand.state()
        return (
            None if arm is None or hand is None else np.r_[arm, hand],
            min(arm_stamp, hand_stamp),
        )

    def command(self, positions, period_s):
        target = self._bounds.check(positions)
        with self._guard:
            self._timed = None
            self._operator_hold_hand = None
            self.arm.command(target[:7], period_s)
            self.hand.command(target[7:], period_s)

    def hold(self):
        with self._guard:
            self._timed = None
            self._operator_hold_hand = None
            try:
                self.arm.hold()
            finally:
                self._hold_hand = self.hand._hold_target().copy()
                self.hand.hold()

    def confirm_hold(self, since_ns, deadline):
        self.arm.confirm_hold(since_ns, deadline)
        self.hand.confirm_hold(since_ns, deadline)
        while time.monotonic() < deadline:
            position, stamp = self.hand.state()
            if stamp >= since_ns and np.max(np.abs(position - self._hold_hand)) <= 0.01:
                return
            time.sleep(0.005)
        raise TimeoutError("Sharpa did not confirm the stopped hand position")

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
            self.codec.joints,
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
            raise ValueError(
                "arm/hand timed trajectory exceeds existing joint speed limit; no retiming"
            )
        origin = time.monotonic() if start_at_s is None else start_at_s
        if start_at_s is None and np.any(
            np.abs(positions[0] - self.state()[0])
            > self.max_velocity * start_delay_s + 1e-9
        ):
            raise ValueError(
                "arm/hand trajectory start exceeds existing joint speed limit"
            )
        arm_completion = (
            None
            if completion is None
            else replace(
                completion,
                position_tolerance=completion.position_tolerance[:7],
                velocity_tolerance=completion.velocity_tolerance[:7],
            )
        )
        with self._guard:
            self._timed = None
            self._operator_hold_hand = None
            status = self.arm.submit_trajectory(
                positions[:, :7],
                times,
                start_delay_s=start_delay_s,
                start_at_s=origin,
                velocities=None if velocities is None else velocities[:, :7],
                accelerations=None if accelerations is None else accelerations[:, :7],
                completion=arm_completion,
            )
            self._timed = (
                trajectory,
                origin + start_delay_s,
                status.submission_id,
                completion,
            )
            return status

    def trajectory_reference(self, at_s):
        with self._guard:
            status = self.arm.trajectory_status()
            if (
                self._timed is not None
                and status is not None
                and status.phase
                in (
                    "accepted",
                    "succeeded",
                )
            ):
                trajectory, origin, _, _ = self._timed
                return trajectory.sample(at_s - origin)[0]
            return self.state()[0]

    def trajectory_status(self):
        status = self.arm.trajectory_status()
        with self._guard:
            if (
                status is not None
                and status.phase == "succeeded"
                and self._timed is not None
            ):
                return replace(
                    status,
                    phase="accepted",
                    detail="waiting for measured Sharpa endpoint",
                )
        return status

    def _tick(self):
        fault = None
        with self._guard:
            if self._timed is None:
                return
            trajectory, origin, identity, completion = self._timed
            try:
                status = self.arm.trajectory_status()
                if status is None or status.submission_id != identity:
                    raise RuntimeError("arm/hand trajectory identity changed")
                if status.phase in ("failed", "rejected", "cancelled", "unknown"):
                    raise RuntimeError("arm trajectory " + status.phase)
                now = time.monotonic()
                if status.phase == "submitted" or now < origin:
                    return
                elapsed = now - origin
                target = trajectory.sample(min(elapsed, trajectory.duration))[0][7:]
                self.hand.command(target, 0.01)
                if elapsed >= trajectory.duration:
                    tolerance = (
                        0.01
                        if completion is None
                        else np.asarray(completion.position_tolerance)[7:]
                    )
                    position, _ = self.hand.state()
                    if np.all(np.abs(position - target) <= tolerance):
                        self._timed = None
                    elif elapsed > trajectory.duration + (
                        3.0 if completion is None else completion.timeout_s
                    ):
                        raise TimeoutError("Sharpa trajectory endpoint was not reached")
            except Exception as error:
                self._timed = None
                fault = "arm/hand trajectory: " + str(error)
                try:
                    self.hold()
                except Exception as stop_error:
                    fault += "; hold unconfirmed: " + str(stop_error)
        if fault:
            self._fault(fault)

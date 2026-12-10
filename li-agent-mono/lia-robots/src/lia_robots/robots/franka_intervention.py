"""Exclusive policy/teleoperation handoff with independently selected arm backends."""

import time

from inspect_robots.errors import SafetyAbort

from ..core.control import command_guard
from .gello_impedance import GelloImpedanceArm, GelloImpedanceEmbodiment
from .parts import Joints, TrajectoryArm


class InterventionArm(TrajectoryArm):
    def __init__(
        self,
        *args,
        policy_backend="trajectory",
        teleop_backend="gello_impedance",
        **kwargs,
    ):
        from .streaming_arm import StreamingArm

        super().__init__(*args, **kwargs)
        self.policy = (
            StreamingArm if policy_backend == "streaming_impedance" else TrajectoryArm
        )(*args, **kwargs)
        self.native = (
            self.policy
            if policy_backend == teleop_backend == "streaming_impedance"
            else (
                StreamingArm
                if teleop_backend == "streaming_impedance"
                else GelloImpedanceArm
            )(*args, **kwargs)
        )
        self.policy_controller = getattr(
            self.policy, "controller", self.native.previous_controller
        )
        if self.native is not self.policy:
            self.native.previous_controller = self.policy_controller
        self.mode = "policy"
        self.transition = None

    def open(self, ros, fault):
        from controller_manager_msgs.srv import SwitchController

        Joints.open(self, ros, fault)
        self.policy.open(ros, fault)
        if self.native is not self.policy:
            self.native.open(ros, fault, activate=False)
        self._switch_client = ros.node.create_client(
            SwitchController,
            self.native.namespace + "/controller_manager/switch_controller",
        )
        if not self._switch_client.wait_for_service(timeout_sec=3):
            raise RuntimeError("controller manager unavailable for EXPO handoff")

    def request_mode(self, mode):
        if (
            mode not in ("policy", "gello")
            or self.transition is not None
            or mode == self.mode
        ):
            raise SafetyAbort("invalid or overlapping controller handoff")
        active = self.native if self.mode == "gello" else self.policy
        if hasattr(active, "hold_ready"):
            active.hold()
            self.transition = mode, None, time.monotonic()
        else:
            self._start_switch(mode)

    def _start_switch(self, mode):
        from controller_manager_msgs.srv import SwitchController

        activate, deactivate = (
            (self.native.controller, self.policy_controller)
            if mode == "gello"
            else (self.policy_controller, self.native.controller)
        )
        if activate == deactivate:
            self.mode = mode
            self.transition = None
            return
        if not self._switch_client.service_is_ready():
            raise RuntimeError("controller manager unavailable during handoff")
        request = SwitchController.Request(
            activate_controllers=[activate],
            deactivate_controllers=[deactivate],
            strictness=SwitchController.Request.STRICT,
        )
        request.timeout.nanosec = 300_000_000
        self._switch_stamp = self._ros.clock.now_ns()
        self.transition = (
            mode,
            self._switch_client.call_async(request),
            time.monotonic(),
        )

    def poll_mode(self):
        if self.transition is None:
            return True
        mode, future, started = self.transition
        if time.monotonic() - started > 0.4:
            raise TimeoutError("controller handoff acknowledgement timed out")
        if future is None:
            active = self.native if self.mode == "gello" else self.policy
            if not active.hold_ready():
                return False
            self._start_switch(mode)
            return self.transition is None
        if not future.done():
            return False
        if not future.result().ok:
            self.transition = None
            raise RuntimeError("controller handoff was rejected")
        destination = self.native if mode == "gello" else self.policy
        if hasattr(destination, "hold_ready"):
            status = destination._status
            if (
                status is None
                or time.monotonic() - destination._status_received_at > 0.1
            ):
                return False
            stamp = status.header.stamp.sec * 10**9 + status.header.stamp.nanosec
            if stamp < self._switch_stamp:
                return False
        self.mode = mode
        self.native.switched = mode == "gello"
        self.transition = None
        return True

    def missing(self):
        return Joints.missing(self) or self.policy.missing()

    def submit_trajectory(self, *args, **kwargs):
        if self.mode != "policy" or self.transition is not None:
            raise SafetyAbort("operator or handoff owns the command path")
        return self.policy.submit_trajectory(*args, **kwargs)

    def trajectory_status(self):
        return self.policy.trajectory_status()

    def command_target(self, positions, period_s, *, hold=False, velocity_limit=None):
        if self.mode != "gello" or self.transition is not None:
            raise SafetyAbort("policy or handoff owns the command path")
        self.native.command_target(
            positions,
            period_s,
            hold=hold,
            **({} if velocity_limit is None else {"velocity_limit": velocity_limit}),
        )

    def target_feedback(self):
        return self.native.target_feedback()

    def command(self, positions, period_s):
        if self.transition is not None:
            raise SafetyAbort("controller handoff owns the command path")
        if self.mode == "gello":
            self.native.command(positions, period_s)
        else:
            self.policy.command(positions, period_s)

    def hold(self):
        if self.transition is not None and not self.poll_mode():
            raise RuntimeError(
                "cannot confirm hold during an unresolved controller handoff"
            )
        if self.mode == "gello":
            self.native.hold()
        else:
            self.policy.hold()

    def confirm_hold(self, since_ns, deadline):
        if self.mode == "gello":
            self.native.confirm_hold(since_ns, deadline)
        else:
            self.policy.confirm_hold(since_ns, deadline)

    def applied(self):
        return self.native.applied()

    def restore_policy(self):
        if self.native is not self.policy:
            self.native.restore()
        self.mode = "policy"

    def restore(self):
        if self.native is not self.policy:
            self.native.restore()
        if hasattr(self.policy, "restore"):
            self.policy.restore()
        self.mode = "policy"


class InterventionFranka(GelloImpedanceEmbodiment):
    def reset(self, scene, *, seed=None):
        if self._ros is not None:
            self.stop()
            self._groups[0].restore_policy()
        return super().reset(scene, seed=seed)

    def request_control_mode(self, mode):
        with command_guard(), self._lock:
            self._refuse()
            if not self._observation_ready:
                raise RuntimeError("reset must complete before controller handoff")
            self._trajectory_session = None
            self._groups[0].request_mode(mode)
            self._command_deadlines[self._groups[0].name] = (
                time.monotonic() + self._hold_timeout_s
            )

    def control_mode_ready(self):
        with self._lock:
            self._refuse()
            switching = self._groups[0].transition is not None
            ready = self._groups[0].poll_mode()
            if switching and ready:
                self._command_deadlines.clear()
            return ready

    def begin_trajectory_control(self):
        with command_guard(), self._lock:
            group = self._groups[0]
            if group.mode != "policy" or group.transition is not None:
                raise SafetyAbort("GELLO or a handoff owns the arm")
            return super().begin_trajectory_control()

    def submit_joint_target(self, target, *, hold=False, velocity_limit=None):
        with command_guard(), self._lock:
            group = self._groups[0]
            if group.mode != "gello" or group.transition is not None:
                raise SafetyAbort("trajectory control or a handoff owns the arm")
            return super().submit_joint_target(
                target, hold=hold, velocity_limit=velocity_limit
            )

    def renew_joint_target(self):
        with command_guard(), self._lock:
            group = self._groups[0]
            if group.mode != "gello" or group.transition is not None:
                raise SafetyAbort("trajectory control or a handoff owns the arm")
            return super().renew_joint_target()

    def close(self):
        try:
            if self._ros is not None:
                self.stop()
                self._groups[0].restore()
        finally:
            self._disconnect()

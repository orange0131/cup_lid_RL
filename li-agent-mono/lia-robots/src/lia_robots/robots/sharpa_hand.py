"""Explicit bounded startup recovery for the Sharpa position interface."""

import logging
import time
from types import SimpleNamespace

import numpy as np

from .parts import PositionHand


class SharpaRecoveryHand(PositionHand):
    def __init__(self, *args, recovery_step_rad, max_state_age_s, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 < recovery_step_rad <= 0.03:
            raise ValueError("Sharpa recovery step must lie in (0, 0.03] rad")
        self._recovery_step = recovery_step_rad
        self._max_state_age_s = max_state_age_s
        self._recovery_available = True
        self._recovery_target = None
        self._recovery_timer = None
        self._recovery_deadline = None
        self._recovery_error = None
        self._velocity = None
        self.recovery_report = None

    def _on_state(self, message):
        try:
            velocity = self.codec.decode(
                SimpleNamespace(name=message.name, position=message.velocity)
            )
            if not np.isfinite(velocity).all():
                raise ValueError("non-finite Sharpa recovery velocity")
        except ValueError as error:
            self._fault(str(error))
            return
        with self._condition:
            self._velocity = velocity
            super()._on_state(message)

    def _hold_target(self):
        if not self._recovery_available:
            self._cancel_recovery_stream()
            return super()._hold_target()
        with self._condition:
            measured, stamp = self.state()
            measured = np.asarray(measured, dtype=float)
            if (
                measured.shape != self.codec.lower.shape
                or not np.isfinite(measured).all()
            ):
                raise ValueError(
                    "Sharpa recovery requires finite measured joint positions"
                )
            outside = (measured < self.codec.lower) | (measured > self.codec.upper)
            if not np.any(outside):
                return self._bounds.check(measured)
            age = (self._ros.clock.now_ns() - stamp) / 1e9
            if not 0 <= age <= self._max_state_age_s:
                raise ValueError("Sharpa recovery requires fresh measured state")
            if self._velocity is None or np.max(np.abs(self._velocity)) > 0.02:
                raise ValueError("Sharpa recovery requires a stationary hand")
            target = measured.copy()
            target[outside] = np.clip(
                measured[outside],
                self.codec.lower[outside] + 0.01,
                self.codec.upper[outside] - 0.01,
            )
            if np.max(np.abs(target - measured)) > self._recovery_step + 1e-9:
                raise ValueError(
                    "Sharpa startup recovery exceeds its bounded correction: "
                    f"required={np.max(np.abs(target - measured)):.6f} rad, "
                    f"allowed={self._recovery_step:.6f} rad"
                )
            return self._bounds.check(target)

    def hold(self):
        with self._condition:
            self._cancel_recovery_stream()
            target = self._hold_target()
            measured = self.state()[0].copy()
            recovering = self._recovery_available and np.any(measured != target)
            self._recovery_available = False
            self._recovery_target = None
            if recovering:
                self._recovery_target = target.copy()
                self.recovery_report = dict(
                    joints=self.codec.joints,
                    measured_position_rad=measured.tolist(),
                    target_position_rad=target.tolist(),
                    max_correction_rad=float(np.max(np.abs(target - measured))),
                    confirmed=False,
                )
                logging.getLogger(__name__).warning(
                    "Sharpa bounded startup recovery: %s", self.recovery_report
                )
            self.command(target, 0.0)
            if recovering:
                self.recovery_report["command_count"] = 1
                self._recovery_deadline = time.monotonic() + 2.0
                self._recovery_timer = self._ros.node.create_timer(
                    1 / 30, self._refresh_recovery_target
                )

    def _cancel_recovery_stream(self):
        with self._condition:
            if self._recovery_timer is not None:
                self._recovery_timer.cancel()
                self._recovery_timer = None

    def _refresh_recovery_target(self):
        with self._condition:
            if self._recovery_timer is None or self._recovery_target is None:
                return
            try:
                if time.monotonic() >= self._recovery_deadline:
                    raise TimeoutError("startup recovery confirmation window expired")
                age = (self._ros.clock.now_ns() - self.state()[1]) / 1e9
                if not 0 <= age <= self._max_state_age_s:
                    raise TimeoutError("startup recovery feedback became stale")
                self.command(self._recovery_target, 0.0)
                self.recovery_report["command_count"] += 1
            except Exception as error:
                self._recovery_error = str(error)
                self._cancel_recovery_stream()
                self._condition.notify_all()

    def confirm_hold(self, since_ns, deadline):
        if self._recovery_target is None:
            return super().confirm_hold(since_ns, deadline)
        try:
            with self._condition:
                self._recovery_deadline = min(self._recovery_deadline, deadline)
            self._confirm_recovery(since_ns, deadline)
        finally:
            with self._condition:
                self._cancel_recovery_stream()

    def _confirm_recovery(self, since_ns, deadline):
        with self._condition:
            previous_stamp, stable = -1, 0
            while time.monotonic() < deadline:
                if self._recovery_error is not None:
                    break
                position, stamp = self.state()
                age = (self._ros.clock.now_ns() - stamp) / 1e9
                valid = (
                    stamp >= since_ns
                    and 0 <= age <= self._max_state_age_s
                    and np.all(position >= self.codec.lower)
                    and np.all(position <= self.codec.upper)
                    and np.max(np.abs(position - self._recovery_target)) <= 0.01
                    and self._velocity is not None
                    and np.max(np.abs(self._velocity)) <= 0.02
                )
                if stamp != previous_stamp:
                    stable = stable + 1 if valid else 0
                    previous_stamp = stamp
                if stable >= 2:
                    self.recovery_report["confirmed"] = True
                    self._recovery_target = None
                    logging.getLogger(__name__).info(
                        "Sharpa bounded startup recovery confirmed in measured feedback"
                    )
                    return
                self._condition.wait(min(0.02, max(0, deadline - time.monotonic())))
            position, stamp = self.state()
            error = np.abs(position - self._recovery_target)
            limiting = int(np.argmax(error))
            diagnostics = dict(
                limiting_joint=self.codec.joints[limiting],
                measured_rad=float(position[limiting]),
                target_rad=float(self._recovery_target[limiting]),
                max_position_error_rad=float(error[limiting]),
                max_velocity_rad_s=float(np.max(np.abs(self._velocity))),
                feedback_age_s=(self._ros.clock.now_ns() - stamp) / 1e9,
                outside_joints=[
                    self.codec.joints[i]
                    for i in np.flatnonzero(
                        (position < self.codec.lower) | (position > self.codec.upper)
                    )
                ],
                command_count=self.recovery_report["command_count"],
                stream_error=self._recovery_error,
            )
            self.recovery_report["diagnostics"] = diagnostics
        raise TimeoutError(
            "Sharpa bounded startup recovery was not confirmed in bounds: "
            + str(diagnostics)
        )

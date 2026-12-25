"""Bumpless right-hand transfer using measured joints and live glove targets."""

import numpy as np


def smoothstep(t):
    t = min(1.0, max(0.0, t))
    return t**3 * (10.0 - 15.0 * t + 6.0 * t**2)


class RightHandTransfer:
    """Align commanded and measured positions before applying glove motion."""

    def __init__(self, previous, measured, now, bounds):
        from deploy.fr3_sharpa_runtime.sdk_direct import _hand_bounds_float32

        self.lower, self.upper = _hand_bounds_float32(bounds)
        self.start = np.asarray(previous, dtype=float).copy()
        self.anchor = np.clip(measured, self.lower, self.upper)
        self.initial_error = np.abs(previous - measured)
        self.start_time = self.last_time = now
        # The quintic's peak slope is 1.875. Keep the existing 1 rad/s limit.
        self.align_s = min(1.0, 1.875 * float(np.max(np.abs(self.anchor - self.start))))
        self.blend_s = 0.6

    def update(self, previous, measured, target, now):
        from deploy.fr3_sharpa_runtime.preflight import FIRST_TARGET_LIMITS_RAD
        from deploy.fr3_sharpa_runtime.sdk_direct import SDK_SLEW_LIMIT_RAD

        limit = FIRST_TARGET_LIMITS_RAD["right_sharpa"]
        step = min(SDK_SLEW_LIMIT_RAD / 2, 1 / 30, max(0.0, now - self.last_time))
        self.last_time = now
        elapsed = now - self.start_time
        error = np.abs(previous - measured)
        if elapsed < self.align_s:
            # Existing grasp error may only be unwound. No glove target is
            # applied before the same tracking gate used for normal following.
            if np.any(error > np.maximum(limit, self.initial_error + 1 / 30)):
                raise RuntimeError("Right hand tracking error grew during alignment")
            desired = self.start + smoothstep(elapsed / self.align_s) * (
                self.anchor - self.start
            )
            desired = np.where(
                error > limit,
                np.clip(
                    desired,
                    np.minimum(previous, measured),
                    np.maximum(previous, measured),
                ),
                desired,
            )
        else:
            if np.any(error > limit):
                raise RuntimeError("Unsafe takeover tracking error: right_sharpa")
            weight = smoothstep((elapsed - self.align_s) / self.blend_s)
            desired = self.anchor + weight * (target - self.anchor)
            # Do not keep accumulating command error against a grasped object.
            lead = limit - 1 / 30
            desired = np.clip(desired, measured - lead, measured + lead)
        desired = np.clip(desired, self.lower, self.upper)
        return previous + np.clip(desired - previous, -step, step)

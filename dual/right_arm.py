"""Feedback-dependent lead limiting for manual right FR3 motion."""

import numpy as np

SLOW_FRACTION = 0.5
STOP_FRACTION = 0.8


def limit_advance(step, error, hard_limit):
    """Slow only the part of a step that would advance beyond half the guard."""
    start = SLOW_FRACTION * hard_limit
    stop = STOP_FRACTION * hard_limit
    direction = np.sign(step)
    # Signed lead along the proposed motion. Retreat has negative lead.
    lead = error * direction
    free = np.maximum(0.0, start - lead)
    distance = np.abs(step)
    in_band = np.maximum(0.0, distance - free)
    remaining = np.clip(stop - lead, 0.0, stop - start)
    # Integrate a linearly decreasing velocity gain through the slow zone.
    # This also handles a single large step crossing into the zone.
    slowed = remaining * -np.expm1(-in_band / (stop - start))
    return np.where(in_band > 0, direction * (free + slowed), step)


class TrackedArm:
    """Apply the lead budget before the existing relative joint mapper."""

    def __init__(self, mapper):
        self.mapper = mapper
        self.reset()

    def reset(self):
        self.mapper.reset()
        self.origin = None
        self.limited_joints = []

    def update(self, leader, previous, measured, now):
        from deploy.fr3_sharpa_runtime.preflight import FIRST_TARGET_LIMITS_RAD

        limit = FIRST_TARGET_LIMITS_RAD["right_fr3"]
        raw = np.asarray(leader, dtype=float)
        if any(
            v.shape != (7,) or not np.isfinite(v).all()
            for v in (raw, previous, measured)
        ):
            raise ValueError("Invalid right FR3 tracking sample")
        if self.origin is None:
            self.origin = raw.copy()
            self.robot_origin = previous.astype(float)
            self.offset = np.zeros(7)

        gain = self.mapper.joint_sensitivity
        desired = self.robot_origin + (raw - self.origin - self.offset) * gain
        # The mapper still enforces its original velocity, travel and joint limits.
        max_step = self.mapper.max_target_velocity * self.mapper.nominal_dt
        step = np.clip(desired - previous, -max_step, max_step)
        error = previous.astype(float) - measured
        allowed = limit_advance(step, error, limit)
        limited = np.abs(allowed - step) > 1e-10
        self.limited_joints = (np.flatnonzero(limited) + 1).tolist()
        # Drop blocked leader travel per joint. A stationary GELLO must not
        # replay the withheld movement when feedback catches up.
        self.offset[limited] += ((desired - previous - allowed) / gain)[limited]
        # Only pass this tick's allowed step, even after a delayed control tick.
        virtual = self.origin + ((previous - self.robot_origin) + allowed) / gain
        target = self.mapper.update(
            virtual, True, measured, now=now, engage_target=previous
        )
        if (
            not np.isfinite(target).all()
            or np.any(
                np.abs(target - measured)
                > np.maximum(STOP_FRACTION * limit, np.abs(error)) + 1e-6
            )
            or np.any(np.abs(target - previous) > max_step + 1e-6)
        ):
            raise RuntimeError(
                "Right FR3 mapper exceeded the tracking or velocity limit"
            )
        return target

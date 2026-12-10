"""Bounded command-motion costs for completed single-arm RTC episodes."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MotionReward:
    version: str = "cap_motion_v1"
    control_hz: float = 20.0
    reference_seconds: float = 20.0
    velocity_soft_rad_s: float = 0.6
    velocity_full_rad_s: float = 1.0
    acceleration_soft_rad_s2: float = 5.0
    acceleration_full_rad_s2: float = 20.0
    velocity_weight: float = 0.03
    acceleration_weight: float = 0.07

    def __post_init__(self):
        numbers = [v for k, v in asdict(self).items() if k != "version"]
        if not all(math.isfinite(v) and v > 0 for v in numbers):
            raise ValueError("motion reward parameters must be finite and positive")
        rates = {"cap_motion_v1": 20.0, "two_lid_sharpa_motion_v1": 30.0}
        if self.version not in rates or self.control_hz != rates[self.version]:
            raise ValueError("unsupported motion reward version or control rate")
        if not (
            self.velocity_soft_rad_s < self.velocity_full_rad_s
            and self.acceleration_soft_rad_s2 < self.acceleration_full_rad_s2
        ):
            raise ValueError("motion reward soft thresholds must precede full cost")
        if (self.velocity_weight + self.acceleration_weight) / (
            self.reference_seconds * self.control_hz
        ) >= 0.5:
            raise ValueError(
                "motion penalty must preserve terminal success reward > 0.5"
            )


def bind_reward_version(checkpoint_dir, settings, *, resuming):
    path = Path(checkpoint_dir) / "motion_reward.json"
    expected = None if settings is None else asdict(MotionReward(**dict(settings)))
    saved = json.loads(path.read_text()) if path.exists() else None
    if resuming and saved != expected:
        raise ValueError(
            "motion reward differs from the saved replay; start a new EXPO_RUN_NAME "
            "instead of resuming an incompatible reward version"
        )
    if not resuming:
        path.write_text(json.dumps(expected, indent=2) + "\n")


def _cost(value, soft, full):
    return float(np.mean(np.clip((np.abs(value) - soft) / (full - soft), 0, 1) ** 2))


def apply_motion_reward(rows, settings):
    cfg = MotionReward(**dict(settings))
    action_dim = 29 if cfg.version == "two_lid_sharpa_motion_v1" else 7
    period = 1 / cfg.control_hz
    previous = previous_velocity = previous_epoch = None
    output = []
    totals = dict(velocity=0.0, acceleration=0.0)
    evaluated = invalid_intervals = 0
    peak_velocity = peak_acceleration = 0.0
    for row in rows:
        meta = dict(row.get("action_metadata", {}))
        if "motion_reward" in meta:
            raise ValueError("motion reward already applied")
        action = np.asarray(row["actions"], dtype=float)
        if action.shape != (action_dim,) or not np.isfinite(action).all():
            raise ValueError(f"motion reward requires finite {action_dim}-joint commands")
        action = action[:7]
        task_reward = float(row["rewards"])
        if not math.isfinite(task_reward):
            raise ValueError("motion reward requires a finite task reward")
        eligible = (
            meta.get("control_source") == "policy"
            and meta.get("action_source") == "submitted_trajectory_reference"
            and not row.get("is_hil", False)
        )
        cv = ca = 0.0
        if eligible:
            stamp = float(meta["reference_at_monotonic_s"])
            if not math.isfinite(stamp):
                raise ValueError("motion reward requires a finite reference timestamp")
            epoch = meta.get("control_epoch", 0)
            if epoch != previous_epoch:
                previous = previous_velocity = None
            if previous is not None:
                old_action, old_stamp = previous
                dt = stamp - old_stamp
                if not 0.5 * period <= dt <= 1.5 * period:
                    previous_velocity = None
                    invalid_intervals += 1
                else:
                    velocity = (action - old_action) / dt
                    cv = _cost(
                        velocity, cfg.velocity_soft_rad_s, cfg.velocity_full_rad_s
                    )
                    peak_velocity = max(peak_velocity, float(np.max(abs(velocity))))
                    evaluated += 1
                    if previous_velocity is not None:
                        old_velocity, old_dt = previous_velocity
                        acceleration = (velocity - old_velocity) / ((dt + old_dt) / 2)
                        ca = _cost(
                            acceleration,
                            cfg.acceleration_soft_rad_s2,
                            cfg.acceleration_full_rad_s2,
                        )
                        peak_acceleration = max(
                            peak_acceleration, float(np.max(abs(acceleration)))
                        )
                    previous_velocity = velocity, dt
            previous, previous_epoch = (action, stamp), epoch
        else:
            previous = previous_velocity = previous_epoch = None
        pv = period / cfg.reference_seconds * cfg.velocity_weight * cv
        pa = period / cfg.reference_seconds * cfg.acceleration_weight * ca
        totals["velocity"] += pv
        totals["acceleration"] += pa
        meta["motion_reward"] = dict(
            version=cfg.version,
            eligible=eligible,
            task_reward=task_reward,
            velocity_cost=cv,
            acceleration_cost=ca,
            velocity_penalty=pv,
            acceleration_penalty=pa,
        )
        output.append(
            {**row, "rewards": task_reward - pv - pa, "action_metadata": meta}
        )
    metrics = {
        "reward/motion_penalty": sum(totals.values()),
        "reward/velocity_penalty": totals["velocity"],
        "reward/acceleration_penalty": totals["acceleration"],
        "motion/evaluated_steps": evaluated,
        "motion/invalid_intervals": invalid_intervals,
        "motion/peak_command_velocity_rad_s": peak_velocity,
        "motion/peak_command_acceleration_rad_s2": peak_acceleration,
    }
    return output, metrics

"""Timed chunk preparation and refill decisions, independent of ROS and device execution."""

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator


@dataclass(frozen=True)
class TimedPlan:
    times: np.ndarray
    positions: np.ndarray
    lead_time_s: float
    metadata: dict

    velocities: np.ndarray | None = None
    start_at_s: float | None = None
    refill_after_s: float | None = None

    @property
    def duration_s(self):
        return self.lead_time_s + float(self.times[-1])

    @cached_property
    def spline(self):
        return CubicHermiteSpline(self.times, self.positions, self.velocities)

    def reference(self, elapsed):
        t = np.clip(elapsed - self.lead_time_s, self.times[0], self.times[-1])
        if self.velocities is not None:
            return self.spline(t)
        return np.array([np.interp(t, self.times, col) for col in self.positions.T])

    def velocity(self, elapsed):
        t = elapsed - self.lead_time_s
        if len(self.times) < 2 or t < self.times[0] or t >= self.times[-1]:
            return np.zeros(self.positions.shape[1])
        if self.velocities is not None:
            return self.spline(t, 1)
        i = max(0, int(np.searchsorted(self.times, t, side="right") - 1))
        return (self.positions[i + 1] - self.positions[i]) / (
            self.times[i + 1] - self.times[i]
        )

    def peaks(self):
        """Exact cubic speed and acceleration extrema, including between knots."""
        c = self.spline.c
        h = np.diff(self.times)[:, None]
        a, b, v = 3 * c[0], 2 * c[1], c[2]
        vertex = np.clip(
            np.divide(-b, 2 * a, out=np.zeros_like(a), where=abs(a) > 1e-12), 0, h
        )
        speed = np.maximum.reduce(
            [abs(v), abs((a * h + b) * h + v), abs((a * vertex + b) * vertex + v)]
        )
        acceleration = np.maximum(abs(b), abs(2 * a * h + b))
        return speed.max(axis=0), acceleration.max(axis=0)

    def position_envelope(self):
        h = np.diff(self.times)[:, None] / 3
        controls = np.concatenate(
            [
                self.positions,
                self.positions[:-1] + h * self.velocities[:-1],
                self.positions[1:] - h * self.velocities[1:],
            ]
        )
        return controls.min(axis=0), controls.max(axis=0)


class RtcController:
    def __init__(self, config, action_space, *, started_at, align_source_time=False):
        self.config = config
        self.align_source_time = align_source_time
        labels = tuple(action_space.semantics.dim_labels)
        self._labels = labels
        self._indices = [config.joint_names.index(name) for name in labels]
        self._lower, self._upper = (
            np.asarray(action_space.low),
            np.asarray(action_space.high),
        )
        self.started_at = started_at
        self.active = None
        self.sent_at = None
        self._starving = self._tracking = None
        self._strikes = 0
        self._last_rejection = None
        if align_source_time:
            self._max_velocity = (
                np.asarray(action_space.semantics.max_step, dtype=float)
                * config.control_hz
            )
            if config.speed_scale != 1.0 or (
                self._max_velocity.shape != (len(config.joint_names),)
                or not np.isfinite(self._max_velocity).all()
                or np.any(self._max_velocity <= 0)
            ):
                raise ValueError(
                    "source-aligned RTC requires speed_scale=1 and device step limits"
                )

    @property
    def refill_at_s(self):
        if self.active is None:
            return None
        after = self.active.refill_after_s
        if after is None:
            after = self.active.duration_s * self.config.refill_ratio
        return self.sent_at + after

    def due(self, now):
        return self.active is None or now >= self.refill_at_s

    def check(self, current, now):
        cfg = self.config
        if now - self.started_at > cfg.max_runtime_s:
            raise TimeoutError("pi0.5 maximum runtime exceeded")
        if self.active is not None:
            error = np.max(np.abs(current - self.active.reference(now - self.sent_at)))
            if error > cfg.track_error:
                self._tracking = now if self._tracking is None else self._tracking
                if now - self._tracking > cfg.track_hold_s:
                    raise ValueError(
                        "measured arm persistently diverged from the trajectory"
                    )
            else:
                self._tracking = None

    def check_waiting(self, now):
        if self.active is None:
            if now - self.started_at > self.config.first_chunk_timeout_s:
                detail = ""
                if self._last_rejection is not None:
                    reason = {
                        key: self._last_rejection[key]
                        for key in (
                            "status",
                            "limiting_joint",
                            "required_peak_velocity_rad_s",
                            "allowed_peak_velocity_rad_s",
                            "start_gap_rad",
                            "bridge_seconds",
                        )
                        if key in self._last_rejection
                    }
                    detail = "; last trajectory rejection: " + str(reason)
                raise TimeoutError("first pi0.5 action chunk timed out" + detail)
        elif self.due(now):
            self._starving = now if self._starving is None else self._starving
            if now - self._starving > self.config.starvation_timeout_s:
                raise TimeoutError("pi0.5 action chunk starvation")

    def prepare(self, ready, current, now):
        plan, rejection = self._prepare(ready, current, now)
        self._last_rejection = rejection
        return plan, rejection

    def _prepare(self, ready, current, now):
        actions, receipt, sampled = ready
        cfg = self.config
        age = now - sampled
        meta = {
            "inference_id": receipt["inference_id"],
            "chunk_age_s": age,
        }
        guidance = receipt.get("rtc_guidance", {})
        if "policy_version" in guidance:
            meta.update(
                policy_version=guidance["policy_version"],
                policy_run_id=guidance["policy_run_id"],
            )
        if not math.isfinite(age) or age < 0 or age > cfg.max_chunk_age_s:
            return None, {**meta, "status": "stale_rejected"}
        actions = np.asarray(actions, dtype=float)
        if (
            actions.shape != (cfg.horizon, len(cfg.joint_names))
            or not np.isfinite(actions).all()
        ):
            raise ValueError("invalid finite model joint chunk")
        if np.any(actions < cfg.envelope[0] - cfg.abort_deviation) or np.any(
            actions > cfg.envelope[1] + cfg.abort_deviation
        ):
            self._strikes += 1
            if self._strikes >= 3:
                raise ValueError("three model chunks exceeded the training envelope")
            return None, {
                **meta,
                "status": "envelope_rejected",
                "strikes": self._strikes,
            }
        self._strikes = 0
        actions = np.clip(
            actions,
            cfg.envelope[0] - cfg.soft_margin,
            cfg.envelope[1] + cfg.soft_margin,
        )[:, self._indices]
        actions = np.clip(actions, self._lower, self._upper)
        if self.align_source_time:
            return self._prepare_aligned(actions, receipt, current, now, age, meta)
        dt = 1 / cfg.control_hz / cfg.speed_scale
        drop = min(
            max(cfg.drop_head, math.ceil(max(0.0, age) / dt)),
            cfg.drop_head_max,
            cfg.horizon - cfg.min_keep_steps,
        )
        actions = actions[drop:]
        if cfg.execute_steps:
            actions = actions[: cfg.execute_steps]
        times, positions = [0.0], [np.asarray(current, dtype=float).copy()]
        for index, target in enumerate(actions):
            previous = positions[-1]
            previous_time = times[-1]
            pieces = max(
                1,
                math.ceil(
                    float(np.max(np.abs(target - previous))) / cfg.max_joint_step
                ),
            )
            stamp = (index + 1) * dt
            for piece in range(1, pieces + 1):
                ratio = piece / pieces
                times.append(previous_time + (stamp - previous_time) * ratio)
                positions.append(previous + (target - previous) * ratio)
        meta.update(drop_steps=drop, execute_steps=len(actions))
        return TimedPlan(
            np.array(times), np.array(positions), cfg.lead_time_s, meta
        ), None

    def _prepare_aligned(self, actions, receipt, current, now, age, meta):
        cfg = self.config
        state_stamp = receipt["source_state_time_s"]
        stamps = [state_stamp, *receipt["source_image_times_s"].values()]
        if not all(math.isfinite(stamp) for stamp in stamps):
            raise ValueError("finite source timestamps required for timed alignment")
        action_age = age - (state_stamp - min(stamps))
        if action_age < -1e-6:
            return None, {**meta, "status": "future_state_rejected"}
        phase = max(0.0, action_age) + cfg.lead_time_s
        dt = 1 / cfg.control_hz
        available = math.floor((len(actions) * dt - phase) / dt + 1e-9)
        keep = available
        if cfg.execute_steps:
            keep = min(keep, cfg.execute_steps)
        meta.update(
            alignment="source_state_grid_v1",
            action_age_s=action_age,
            source_phase_s=phase,
            drop_steps=math.floor(phase / dt),
            execute_steps=keep,
        )
        prefix = receipt.get("rtc_prefix")
        if prefix is not None:
            length = prefix["prefix_length"]
            meta.update(
                rtc_prefix_length=length,
                rtc_prefix_source_inference_id=prefix.get("source_inference_id"),
            )
            expected_source = (
                None if self.active is None else self.active.metadata["inference_id"]
            )
            if (
                prefix["conditioned"] != (self.active is not None)
                or prefix.get("source_inference_id") != expected_source
            ):
                return None, {**meta, "status": "rtc_prefix_reference_stale_rejected"}
            if length and phase > length * dt + 1e-6:
                return None, {**meta, "status": "rtc_prefix_coverage_rejected"}
        if keep < cfg.min_keep_steps:
            return None, {**meta, "status": "insufficient_future_rejected"}
        rolling = cfg.execute_steps > 0 and available > keep
        brake_s = cfg.handoff_blend_steps * dt if rolling else 0.0
        refill_after_s = keep * dt * cfg.refill_ratio if rolling else None
        times = np.arange(keep + 1) * dt
        source_times = np.arange(1, len(actions) + 1) * dt
        target_times = np.arange(1, keep + 1 + int(rolling)) * dt
        targets = np.array(
            [np.interp(phase + target_times, source_times, col) for col in actions.T]
        ).T
        anchor = np.asarray(current, dtype=float)
        velocity = np.zeros_like(anchor)
        prefix_times = np.array([0.0, cfg.lead_time_s])
        prefix_positions = np.tile(anchor, (2, 1))
        prefix_velocities = np.zeros_like(prefix_positions)
        meta["handoff_anchor"] = "measured"
        if self.active is not None:
            elapsed = now - self.sent_at
            tracking_error = np.abs(self.active.reference(elapsed) - current)
            meta["tracking_error_rad"] = tracking_error.tolist()
            if np.any(tracking_error > cfg.track_error):
                limiting = int(np.argmax(tracking_error))
                return None, {
                    **meta,
                    "status": "handoff_unreachable_rejected",
                    "limiting_joint": self._labels[limiting],
                    "allowed_tracking_error_rad": cfg.track_error,
                }
            old_knots = self.active.times + self.active.lead_time_s - elapsed
            prefix_times = np.r_[
                0.0,
                old_knots[(old_knots > 1e-9) & (old_knots < cfg.lead_time_s - 1e-9)],
                cfg.lead_time_s,
            ]
            prefix_positions = np.array(
                [self.active.reference(elapsed + t) for t in prefix_times]
            )
            prefix_velocities = np.array(
                [self.active.velocity(elapsed + t) for t in prefix_times]
            )
            anchor, velocity = prefix_positions[-1], prefix_velocities[-1]
            meta["handoff_anchor"] = "previous_reference"
        meta.update(
            handoff_error_rad=np.abs(anchor - current).tolist(),
            handoff_velocity_rad_s=velocity.tolist(),
            trajectory_start_at_monotonic_s=now,
            overlap_s=cfg.lead_time_s,
            interpolation="cubic_hermite_overlap_v2",
            model_window_end_s=cfg.lead_time_s + keep * dt,
            fallback_brake_s=brake_s,
            terminal_policy="rolling_with_braking_guard_v1"
            if rolling
            else "stop_at_model_end_v1",
        )
        limit = np.minimum(self._max_velocity, cfg.max_joint_step / dt)

        def make_plan(positions, velocities, details):
            velocities = velocities.copy()
            if rolling:
                velocities[-1] = np.clip(
                    velocities[-1],
                    2 * (self._lower - positions[-1]) / brake_s,
                    2 * (self._upper - positions[-1]) / brake_s,
                )
            full_times = np.r_[prefix_times[:-1], cfg.lead_time_s + times]
            full_positions = np.vstack([prefix_positions[:-1], positions])
            full_velocities = np.vstack([prefix_velocities[:-1], velocities])
            if rolling:
                full_times = np.r_[full_times, full_times[-1] + brake_s]
                full_positions = np.vstack(
                    [full_positions, positions[-1] + velocities[-1] * brake_s / 2]
                )
                full_velocities = np.vstack(
                    [full_velocities, np.zeros_like(velocities[-1])]
                )
            details["refill_after_s"] = (
                refill_after_s
                if refill_after_s is not None
                else float(full_times[-1]) * cfg.refill_ratio
            )
            return TimedPlan(
                full_times,
                full_positions,
                0.0,
                details,
                full_velocities,
                now,
                refill_after_s,
            )

        best = None
        closest = None

        def record_candidate(peak_velocity, goal, bridge):
            nonlocal closest
            ratio = peak_velocity / limit
            limiting = int(np.argmax(ratio))
            if closest is None or ratio[limiting] < closest[0]:
                closest = (
                    float(ratio[limiting]),
                    {
                        "limiting_joint": self._labels[limiting],
                        "required_peak_velocity_rad_s": float(peak_velocity[limiting]),
                        "allowed_peak_velocity_rad_s": float(limit[limiting]),
                        "start_gap_rad": float(abs(goal[limiting] - anchor[limiting])),
                        "bridge_seconds": bridge * dt,
                    },
                )

        bridge_max = keep if rolling else min(6, keep)
        for bridge in range(min(cfg.handoff_blend_steps, keep), bridge_max + 1):
            for speed_fraction in (1.0, 2 / 3):
                tail = targets[bridge - 1 :].copy()
                for i in range(1, len(tail)):
                    tail[i] = np.clip(
                        tail[i],
                        tail[i - 1] - limit * dt * speed_fraction,
                        tail[i - 1] + limit * dt * speed_fraction,
                    )
                tail_times = np.arange(len(tail)) * dt
                tail_velocities = np.zeros_like(tail)
                if len(tail) > 1:
                    tail_velocities = np.clip(
                        PchipInterpolator(tail_times, tail).derivative()(tail_times),
                        -limit,
                        limit,
                    )
                tail = tail[: keep - bridge + 1]
                tail_velocities = tail_velocities[: len(tail)]
                if rolling:
                    tail_velocities[-1] = np.clip(
                        tail_velocities[-1],
                        2 * (self._lower - tail[-1]) / brake_s,
                        2 * (self._upper - tail[-1]) / brake_s,
                    )
                else:
                    tail_velocities[-1] = 0.0
                blend = CubicHermiteSpline(
                    [0.0, bridge * dt],
                    [anchor, tail[0]],
                    [velocity, tail_velocities[0]],
                )
                positions = np.vstack([blend(times[:bridge]), tail])
                velocities = np.vstack([blend(times[:bridge], 1), tail_velocities])
                correction = np.abs(tail - targets[bridge - 1 : keep])
                maximum = float(correction.max())
                details = {
                    **meta,
                    "bridge_steps": bridge,
                    "bridge_seconds": bridge * dt,
                    "adaptive_bridge": False,
                    "velocity_projection": "bounded_cubic_v2",
                    "velocity_projected": maximum > 1e-9,
                    "velocity_limit_rad_s": limit.tolist(),
                    "requested_peak_velocity_rad_s": (
                        np.abs(
                            np.diff(np.vstack([anchor, targets[:keep]]), axis=0)
                        ).max(axis=0)
                        / dt
                    ).tolist(),
                    "max_velocity_correction_rad": maximum,
                    "velocity_corrected_joint_samples": int((correction > 1e-9).sum()),
                }
                plan = make_plan(positions, velocities, details)
                peak_velocity, peak_acceleration = plan.peaks()
                record_candidate(peak_velocity, tail[0], bridge)
                lower, upper = plan.position_envelope()
                if (
                    np.any(peak_velocity > limit + 1e-9)
                    or np.any(lower < self._lower)
                    or np.any(upper > self._upper)
                ):
                    continue
                details.update(
                    peak_velocity_rad_s=peak_velocity.tolist(),
                    peak_acceleration_rad_s2=peak_acceleration.tolist(),
                )
                if best is None or maximum < best[0]:
                    best = maximum, plan
                if maximum <= 1e-9:
                    return plan, None
        if best is not None:
            maximum, plan = best
            if maximum <= cfg.max_velocity_correction_rad + 1e-9:
                return plan, None
            return None, {
                **plan.metadata,
                "status": "velocity_correction_rejected",
                "velocity_correction_limit_rad": cfg.max_velocity_correction_rad,
            }
        if rolling:
            future_times = np.arange(1, available + 1) * dt
            future_targets = np.array(
                [
                    np.interp(phase + future_times, source_times, col)
                    for col in actions.T
                ]
            ).T
            future_velocities = np.clip(
                PchipInterpolator(future_times, future_targets).derivative()(
                    future_times
                ),
                -limit,
                limit,
            )
            future_velocities[-1] = 0.0
            for bridge in range(keep + 1, available + 1):
                for speed_fraction in (1.0, 2 / 3):
                    goal = future_targets[bridge - 1]
                    goal_velocity = future_velocities[bridge - 1] * speed_fraction
                    connection = TimedPlan(
                        np.array([0.0, bridge * dt]),
                        np.array([anchor, goal]),
                        0.0,
                        {},
                        np.array([velocity, goal_velocity]),
                    )
                    lower, upper = connection.position_envelope()
                    peak_velocity, _ = connection.peaks()
                    record_candidate(peak_velocity, goal, bridge)
                    if (
                        np.any(peak_velocity > limit + 1e-9)
                        or np.any(lower < self._lower)
                        or np.any(upper > self._upper)
                    ):
                        continue
                    positions = connection.spline(times)
                    velocities = connection.spline(times, 1)
                    details = {
                        **meta,
                        "bridge_steps": bridge,
                        "bridge_seconds": bridge * dt,
                        "adaptive_bridge": True,
                        "bridge_goal_position_rad": goal.tolist(),
                        "bridge_goal_velocity_rad_s": goal_velocity.tolist(),
                        "bridge_goal_source_time_s": phase + bridge * dt,
                        "bridge_model_deviation_max_rad": float(
                            abs(positions[1:] - targets[:keep]).max()
                        ),
                        "velocity_projection": "bounded_cubic_v2",
                        "velocity_projected": False,
                        "velocity_limit_rad_s": limit.tolist(),
                        "max_velocity_correction_rad": 0.0,
                        "velocity_corrected_joint_samples": 0,
                    }
                    plan = make_plan(positions, velocities, details)
                    lower, upper = plan.position_envelope()
                    peak_velocity, peak_acceleration = plan.peaks()
                    record_candidate(peak_velocity, goal, bridge)
                    if (
                        np.any(peak_velocity > limit + 1e-9)
                        or np.any(lower < self._lower)
                        or np.any(upper > self._upper)
                    ):
                        continue
                    details.update(
                        peak_velocity_rad_s=peak_velocity.tolist(),
                        peak_acceleration_rad_s2=peak_acceleration.tolist(),
                    )
                    return plan, None
        return None, {
            **meta,
            **({} if closest is None else closest[1]),
            "status": "velocity_alignment_rejected",
        }

    def commit(self, plan, submitted_at):
        self.active = plan
        self.sent_at = submitted_at if plan.start_at_s is None else plan.start_at_s
        self._starving = None

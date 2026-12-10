"""Sequential lemon-cut task driven by one Inspect observation and action at a time."""

import math
from threading import Event
import time
import uuid

import numpy as np
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.types import Action, ActionChunk

STAGES = (
    "detect_lemon",
    "lemon_pregrasp_hand",
    "lemon_pregrasp",
    "lemon_grasp",
    "lemon_grasp_hand",
    "lemon_lift",
    "lemon_place",
    "knife_above",
    "knife_pregrasp_hand",
    "knife_pregrasp",
    "knife_grasp",
    "knife_grasp_hand",
    "knife_lift",
    "knife_place",
    "cut_gains",
    "cut_alignment",
    "cut_playback",
    "restore_gains",
    "push",
    "pushed",
    "push_grasp",
    "post_push_cut_gains",
    "post_push_cut_alignment",
    "post_push_cut",
    "post_push_restore_gains",
    "lemon_release",
    "complete",
)
HANDS = {
    "lemon_pregrasp_hand": ("lemon", "PREGRASP", "sharpa"),
    "lemon_grasp_hand": ("lemon", "GRASP", "sharpa"),
    "knife_pregrasp_hand": ("knife", "PREGRASP", "g20"),
    "knife_grasp_hand": ("knife", "GRASP", "g20"),
    "push": ("lemon", "PUSH_CONTACT", "sharpa"),
    "pushed": ("lemon", "PUSHED", "sharpa"),
    "push_grasp": ("lemon", "PUSH_GRASP", "sharpa"),
    "lemon_release": ("lemon", "RELEASE", "sharpa"),
}


class PolicyCancelled(RuntimeError):
    pass


class LemonCutPolicy:
    name = "lemon_cut"

    def __init__(
        self,
        info,
        *,
        data,
        perception,
        motion,
        hands,
        gains,
        state_key="joint_pos",
        arrival_timeout_s=5.0,
        max_observation_gap_s=0.2,
        cancelled=None,
        on_stage=None,
    ):
        semantics = info.action_space.semantics
        self.names = tuple(semantics.dim_labels or ())
        if (
            not self.names
            or semantics.control_mode != "joint_pos"
            or len(set(self.names)) != len(self.names)
            or info.action_space.shape != (len(self.names),)
        ):
            raise ValueError("lemon-cut requires named absolute joint-position actions")
        if any(
            not math.isfinite(v) or v <= 0
            for v in (info.control_hz or 0, arrival_timeout_s, max_observation_gap_s)
        ):
            raise ValueError(
                "frequency and feedback deadlines must be finite and positive"
            )
        self.info = PolicyInfo(
            self.name,
            info.action_space,
            info.observation_space,
            control_hz=info.control_hz,
        )
        self.config = PolicyConfig(action_horizon=1, replan_interval=1)
        self.data, self.perception, self.motion, self.hands, self.gains = (
            data,
            perception,
            motion,
            hands,
            gains,
        )
        self.state_key, self.arrival_timeout_s = state_key, arrival_timeout_s
        self.period, self.max_gap = 1 / info.control_hz, max_observation_gap_s
        self.cancelled = cancelled if cancelled is not None else Event()
        self.on_stage = on_stage
        self._indices = {name: i for i, name in enumerate(self.names)}
        self._gains_active = False
        self._recordings = [
            self._trajectory(tr) for tr in (data.trajectory, data.post_push_trajectory)
        ]
        gains.validate(data.config["gains"])
        self._hands = {}
        transport = data.config["hand_transport"]
        for stage, (obj, command, group) in HANDS.items():
            profile = data.config["hand_profiles"][data.config[obj]["hand_profile"]]
            preset = profile["commands"][command]
            values, _ = hands.resolve(
                profile["hand"],
                data.config["hand_joint_names"][group],
                preset["positions"],
            )
            indices, positions = self._target(values)
            dwell = (
                preset.get("duration_sec", transport["default_duration_sec"])
                + (transport["repeat_count"] - 1) * transport["publish_period_sec"]
            )
            if not math.isfinite(dwell) or dwell < 0:
                raise ValueError("invalid hand dwell")
            self._hands[stage] = indices, positions, dwell
        self.reset(None)

    @property
    def stage(self):
        return STAGES[min(len(self.completed), len(STAGES) - 1)]

    def reset(self, scene):
        if self._gains_active:
            raise RuntimeError("stop the embodiment and close the policy before reset")
        self.completed, self._status, self._error = [], "running", None
        self._previous, self._command, self._strict_gap = None, None, False
        self._last_action = None
        self._steps = self._run()

    def close(self):
        if self._gains_active:
            self.gains.restore()
            self._gains_active = False

    def result(self):
        return dict(
            execution_status=self._status,
            sequence_complete=self._status == "completed",
            physical_success=None,
            stage=self.stage,
            completed_stages=list(self.completed),
            **({"error": self._error} if self._error else {}),
        )

    def act(self, observation):
        if self._status in ("failed", "cancelled"):
            raise RuntimeError("policy has failed; stop and reset before continuing")
        try:
            self._check_cancelled()
            if self._observe(observation):
                self._last_action = (
                    next(self._steps)
                    if self._status != "completed"
                    else self._action("complete")
                )
            self._check_cancelled()
            return ActionChunk([self._last_action], control_hz=self.info.control_hz)
        except Exception as error:
            self._status = (
                "cancelled"
                if self.cancelled.is_set() or isinstance(error, PolicyCancelled)
                else "failed"
            )
            self._error = {"type": type(error).__name__, "message": str(error)}
            self._event("stage_failed", self.stage, error=self._error)
            raise

    def _observe(self, observation):
        measured, now = (
            np.asarray(observation.state[self.state_key], dtype=float),
            observation.state_time,
        )
        if measured.shape != (len(self.names),) or not np.isfinite(measured).all():
            raise ValueError("finite measured joint positions required")
        if not math.isfinite(now):
            raise ValueError("finite source time required")
        velocity = np.zeros_like(measured)
        if self._previous is not None:
            previous_time, previous_positions = self._previous
            elapsed = now - previous_time
            if elapsed < 0:
                raise ValueError("source time moved backwards")
            if elapsed == 0:
                return False
            if (
                self._strict_gap
                and elapsed > self.max_gap
                and not math.isclose(elapsed, self.max_gap, rel_tol=1e-6)
            ):
                raise TimeoutError("source time gap exceeded")
            velocity = (measured - previous_positions) / elapsed
        self._previous = now, measured.copy()
        self._observation, self._measured, self._now, self._velocity = (
            observation,
            measured,
            now,
            velocity,
        )
        if self._command is None:
            self._command = measured.copy()
        return True

    def _target(self, values):
        if not values or any(name not in self._indices for name in values):
            raise ValueError("targets require declared joints")
        indices, positions = (
            [self._indices[n] for n in values],
            np.array(list(values.values()), dtype=float),
        )
        if not np.isfinite(positions).all():
            raise ValueError("targets require finite positions")
        low, high = self.info.action_space.low, self.info.action_space.high
        if (
            low is not None
            and np.any(positions < np.broadcast_to(low, (len(self.names),))[indices])
        ) or (
            high is not None
            and np.any(positions > np.broadcast_to(high, (len(self.names),))[indices])
        ):
            raise ValueError("target exceeds declared action limits")
        return indices, positions

    def _trajectory(self, trajectory):
        if not trajectory.points or not trajectory.joint_names:
            raise ValueError("empty trajectory")
        if len(set(trajectory.joint_names)) != len(trajectory.joint_names):
            raise ValueError("trajectory joint names must be unique")
        times = np.array([point.time_from_start_s for point in trajectory.points])
        if not np.isfinite(times).all() or times[0] < 0:
            raise ValueError("trajectory time must be finite and nonnegative")
        if np.any(np.diff(times) < self.period - 1e-8):
            raise ValueError("control frequency cannot consume every trajectory point")
        points = []
        for point in trajectory.points:
            indices, positions = self._target(
                dict(zip(trajectory.joint_names, point.positions, strict=True))
            )
            points.append(positions)
        return indices, times, np.array(points)

    def _check_cancelled(self):
        if self.cancelled.is_set():
            raise PolicyCancelled("lemon policy cancelled")

    def _event(self, event, stage, **values):
        if self.on_stage is not None:
            self.on_stage({"event": event, "stage": stage, **values})
        self._check_cancelled()

    def _action(self, stage, **meta):
        if stage == "complete":
            meta.update(request_stop=True, stop_reason="sequence_complete")
        return Action(self._command.copy(), meta={"stage": stage, **meta})

    def _wait(self, stage, indices, goal, tolerance, earliest):
        while True:
            error = np.max(np.abs(self._measured[indices] - goal))
            speed = np.max(np.abs(self._velocity[indices]))
            if self._now >= earliest and error <= tolerance and speed <= 0.1:
                return
            if self._now > earliest + self.arrival_timeout_s:
                raise TimeoutError(f"{stage}: arrival deadline exceeded")
            yield self._action(stage)

    def _start_motion(self, stage, indices, first, tolerance):
        start = self._measured[indices].copy()
        self._strict_gap = False
        yield self._action(stage)
        self._strict_gap = True
        if np.max(np.abs(self._measured[indices] - start)) > 0.01:
            raise ValueError("actual arm start moved while planning")
        if np.max(np.abs(self._velocity[indices])) > 0.1:
            raise ValueError("trajectory requires measured stationary joints")
        if np.max(np.abs(self._measured[indices] - first)) > tolerance:
            raise ValueError("trajectory start differs from actual feedback")

    def _play(self, stage, trajectory, tolerance):
        indices, times, points = trajectory
        yield from self._start_motion(stage, indices, points[0], tolerance)
        started = self._now
        due, previous_time = started, 0.0
        for index, (time, point) in enumerate(zip(times, points, strict=True)):
            due += time - previous_time
            while self._now + 1e-8 < due:
                yield self._action(stage)
            due, previous_time = self._now, time
            self._command[indices] = point
            earliest = self._now + self.period
            yield self._action(
                stage,
                point_index=index,
                point_time_s=float(time),
                playback_time_s=self._now - started,
            )
        yield from self._wait(stage, indices, points[-1], 0.01, earliest)

    def _trajectory_for(self, stage, targets):
        raise NotImplementedError

    def _plan(self, stage, targets):
        operation_id, started = uuid.uuid4().hex, time.monotonic()
        self._event(
            "planning_started",
            stage,
            operation_id=operation_id,
            backend=type(self.motion).__name__,
            targets=targets,
        )
        try:
            trajectory = self._trajectory_for(stage, targets)
            if (
                not trajectory.joints
                or len(set(trajectory.joints)) != len(trajectory.joints)
                or not math.isfinite(trajectory.duration)
                or trajectory.duration < 0
                or trajectory.model_digest != self.motion.model.digest
            ):
                raise ValueError("invalid planned trajectory")
            indices, first = self._target(
                dict(zip(trajectory.joints, trajectory.sample(0.0)[0], strict=True))
            )
        except Exception as error:
            self._event(
                "planning_failed",
                stage,
                operation_id=operation_id,
                duration_seconds=time.monotonic() - started,
                error=str(error),
            )
            raise
        self._event(
            "planning_completed",
            stage,
            operation_id=operation_id,
            duration_seconds=time.monotonic() - started,
            trajectory_seconds=trajectory.duration,
            joints=trajectory.joints,
        )
        self._check_cancelled()
        yield from self._start_motion(stage, indices, first, 0.01)
        started = self._now
        while True:
            elapsed = min(self._now - started, trajectory.duration)
            _, point = self._target(
                dict(zip(trajectory.joints, trajectory.sample(elapsed)[0], strict=True))
            )
            self._command[indices] = point
            earliest = self._now + self.period
            yield self._action(stage, plan_time_s=elapsed)
            if elapsed >= trajectory.duration:
                break
        yield from self._wait(stage, indices, point, 0.01, earliest)

    def _run(self):
        config, targets = self.data.config, {}
        for stage in STAGES:
            self._event("stage_started", stage)
            if stage == "detect_lemon":
                targets = self.perception.resolve(config, self._observation)
                if not targets:
                    raise ValueError("perception returned no targets")
            elif stage in self._hands:
                indices, goal, dwell = self._hands[stage]
                self._command[indices] = goal
                earliest = self._now + dwell
                self._strict_gap = True
                yield self._action(stage)
                while self._now < earliest:
                    yield self._action(stage)
            elif stage in ("cut_gains", "post_push_cut_gains"):
                self._gains_active = True
                self.gains.apply(
                    config["gains"]["cut_hold"], config["gains"]["nominal"]
                )
            elif stage in ("restore_gains", "post_push_restore_gains"):
                self.close()
            elif stage != "complete":
                recording = self._recordings[int(stage.startswith("post_push"))]
                alignment = stage in ("cut_alignment", "post_push_cut_alignment")
                playback = stage in ("cut_playback", "post_push_cut")
                tolerance = config["execution"]["start_execute_tolerance"]
                if alignment or playback:
                    indices, _, points = recording
                    error = np.max(np.abs(self._measured[indices] - points[0]))
                    limit = (
                        config["execution"]["start_plan_tolerance"]
                        if alignment
                        else tolerance
                    )
                    if error > limit:
                        raise ValueError(
                            "recorded trajectory start differs from actual feedback"
                        )
                if alignment and error <= tolerance:
                    self._strict_gap = True
                    earliest = self._now
                    yield self._action(stage)
                    yield from self._wait(
                        stage, indices, points[0], tolerance, earliest
                    )
                else:
                    if playback:
                        yield from self._play(stage, recording, tolerance)
                    else:
                        yield from self._plan(stage, targets)
            self._check_cancelled()
            self._event("stage_completed", stage)
            self.completed.append(stage)
            self._strict_gap = False
            if stage == "complete":
                self._status = "completed"
            yield self._action(stage)

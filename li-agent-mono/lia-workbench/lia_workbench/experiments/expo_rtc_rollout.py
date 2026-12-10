"""Local 20 Hz rollout; the EXPO socket carries inference and completed episodes."""

from contextvars import copy_context
from dataclasses import asdict
import hashlib
import os
from queue import Empty, Full, Queue
import sys
import threading
import time
import uuid

import numpy as np
from inspect_robots.scene import Scene

from lia_policies.pi05_single_franka.client import Pi05SingleFrankaPolicy
from lia_policies.pi05_single_franka.expo_transport import ExpoInferenceMailbox
from lia_policies.pi05_single_franka.protocol import SingleFrankaConfig
from .expo_rollout import Rollout
from .expo_jev_reward import UnknownRewardOutcome
from .expo_intervention import JointTargetExecution
from .expo_episode_transport import ENCODING, PAGE_STEPS, encode_page


class _TimedExecution:
    def __init__(self, body, policy, log, cancelled):
        from lia_policies.pi05_single_franka.rtc import RtcController

        self.body, self.policy, self.log, self.cancelled = body, policy, log, cancelled
        self.session = body.begin_trajectory_control()
        self.scheduler = RtcController(
            policy.settings,
            body.info.action_space,
            started_at=time.monotonic(),
            align_source_time=True,
        )
        self.pending = self.active_id = self.last_status = None
        self.pending_reference = None
        self.rtc_reference = None
        self.rtc_request_pending = False
        mailbox = getattr(policy, "client", None)
        if getattr(mailbox, "rtc_enabled", False):
            from lia_policies.pi05_single_franka.guidance import RtcReference

            self.rtc_reference = RtcReference(
                policy.settings,
                body.info.action_space.semantics.dim_labels,
                prefix_steps=getattr(mailbox, "fixed_prefix_steps", None),
            )
            mailbox.context_provider = (
                lambda receipt, budget: self.rtc_reference.context(
                    receipt,
                    source_now=body.clock.now_ns() / 1e9,
                    monotonic_now=time.monotonic(),
                    inference_budget_s=budget,
                )
            )
        self.active_submitted_at = None
        self.hold_target = np.asarray(
            body.get_observation().state["joint_pos"], dtype=float
        ).copy()

    def poll(self):
        status = self.body.trajectory_status(self.session)
        if status is not None:
            key = status.submission_id, status.phase
            if key != self.last_status:
                self.log({"event": "trajectory_status", **asdict(status)})
                self.last_status = key
            if status.phase in ("unknown", "rejected", "failed", "cancelled"):
                raise RuntimeError(f"trajectory {status.phase}: {status.detail}")
        expected = self.pending[1].submission_id if self.pending else self.active_id
        if expected is not None and (
            status is None or status.submission_id != expected
        ):
            raise RuntimeError("trajectory submission identity changed unexpectedly")
        if self.pending is not None:
            plan, submitted = self.pending
            acceptance_budget = min(
                self.policy.settings.send_timeout_s,
                1 / self.policy.settings.control_hz,
            )
            origin = (
                submitted.submitted_at_s if plan.start_at_s is None else plan.start_at_s
            )
            handoff_deadline = (
                origin + plan.metadata["overlap_s"]
                if plan.start_at_s is not None and "overlap_s" in plan.metadata
                else float("inf")
            )
            if status.phase in ("accepted", "succeeded"):
                accepted_at = status.accepted_at_s
                if accepted_at is None:
                    accepted_at = time.monotonic()
                self.log(
                    dict(
                        event="trajectory_acceptance_timing",
                        submission_id=submitted.submission_id,
                        preparation_s=submitted.submitted_at_s - origin,
                        confirmation_s=accepted_at - submitted.submitted_at_s,
                        confirmation_budget_s=acceptance_budget,
                        handoff_elapsed_s=accepted_at - origin,
                        handoff_budget_s=plan.metadata.get("overlap_s"),
                    )
                )
                if not 0 <= accepted_at - submitted.submitted_at_s <= acceptance_budget:
                    raise TimeoutError(
                        "trajectory acceptance exceeds one replay period; no replay"
                    )
                if accepted_at > handoff_deadline:
                    raise TimeoutError("trajectory missed handoff deadline; no replay")
                self.scheduler.commit(plan, submitted.submitted_at_s)
                if (
                    self.rtc_reference is not None
                    and self.pending_reference is not None
                ):
                    actions, receipt = self.pending_reference
                    self.rtc_reference.commit(plan, actions, receipt, origin)
                self.pending_reference = None
                self.active_id, self.pending = submitted.submission_id, None
                self.active_submitted_at = submitted.submitted_at_s
            elif time.monotonic() > min(
                submitted.submitted_at_s + acceptance_budget, handoff_deadline
            ):
                raise TimeoutError("trajectory goal acceptance timed out")
        self.body.renew_control_lease(self.session)

    def _request_rtc_inference(self, observation):
        if self.rtc_request_pending or self.pending is not None:
            return
        budget = self.policy.client.inference_budget_s
        if not self.scheduler.due(time.monotonic() + budget):
            return
        # Keep one result outstanding until its trajectory is accepted or rejected.
        self.rtc_request_pending = self.policy.submit_observation(observation)
        if self.rtc_request_pending:
            active = self.scheduler.active
            self.log(
                dict(
                    event="pi05_rtc_schedule",
                    status="inference_requested",
                    source_state_time_s=observation.state_time,
                    reference_inference_id=(
                        None if active is None else active.metadata.get("inference_id")
                    ),
                    inference_budget_s=budget,
                    refill_at_monotonic_s=self.scheduler.refill_at_s,
                )
            )

    def action(self, observation):
        from .pi05_single_franka import _model_trajectory

        if self.rtc_reference is None:
            self.policy.submit_observation(observation)
        now = time.monotonic()
        current = np.asarray(observation.state["joint_pos"], dtype=float)
        self.scheduler.check(current, now)
        if self.pending is None and self.scheduler.due(now):
            ready = self.policy.take_ready()
            if ready is not None:
                self.rtc_request_pending = False
            if (
                ready is not None
                and self.rtc_reference is not None
                and self.scheduler.active is not None
            ):
                guidance = ready[1].get("rtc_guidance", {})
                active_id = self.scheduler.active.metadata.get("inference_id")
                source_age = (
                    self.body.clock.now_ns() / 1e9 - ready[1]["source_state_time_s"]
                )
                if (
                    not guidance.get("guided")
                    or guidance.get("source_inference_id") != active_id
                    or source_age + self.policy.settings.lead_time_s
                    > guidance.get("delay_steps", 0) / self.policy.settings.control_hz
                ):
                    self.log(
                        dict(
                            event="pi05_trajectory",
                            status="rtc_reference_stale_rejected",
                            inference_id=ready[1]["inference_id"],
                            guided=guidance.get("guided", False),
                            reference_inference_id=guidance.get("source_inference_id"),
                            active_inference_id=active_id,
                            source_age_s=source_age,
                            required_prefix_s=source_age
                            + self.policy.settings.lead_time_s,
                            guided_prefix_s=guidance.get("delay_steps", 0)
                            / self.policy.settings.control_hz,
                        )
                    )
                    ready = None
            if ready is not None:
                plan, rejection = self.scheduler.prepare(ready, current, now)
                if rejection is not None:
                    self.log({"event": "pi05_trajectory", **rejection})
                else:
                    trajectory = _model_trajectory(self.body, plan)
                    self.log(
                        {
                            "event": "trajectory_submission_started",
                            **plan.metadata,
                            "joints": trajectory.joints,
                            "positions": trajectory.positions,
                            "velocities_rad_s": trajectory.velocities,
                            "time_from_start_s": trajectory.times + plan.lead_time_s,
                        }
                    )
                    if self.cancelled():
                        raise RuntimeError(
                            "local RTC cancelled before trajectory submission"
                        )
                    if time.monotonic() - plan.start_at_s >= min(
                        self.policy.settings.lead_time_s,
                        1 / self.policy.settings.control_hz,
                    ):
                        self.log(
                            {
                                "event": "pi05_trajectory",
                                **plan.metadata,
                                "status": "submission_window_rejected",
                            }
                        )
                        if self.rtc_reference is not None:
                            self._request_rtc_inference(observation)
                        self.scheduler.check_waiting(time.monotonic())
                        return self.reference()
                    submitted = self.body.submit_trajectory(
                        self.session,
                        trajectory,
                        start_delay_s=plan.lead_time_s,
                        start_at_s=plan.start_at_s,
                    )
                    self.pending = plan, submitted
                    self.pending_reference = (
                        np.asarray(ready[0]).copy(),
                        dict(ready[1]),
                    )
                    self.log(
                        {
                            "event": "trajectory_submitted",
                            **plan.metadata,
                            **asdict(submitted),
                        }
                    )
                    self.poll()
        if self.rtc_reference is not None:
            self._request_rtc_inference(observation)
        self.scheduler.check_waiting(now)
        return self.reference(now)

    def reference(self, now=None):
        now = time.monotonic() if now is None else now
        # Replay stores the scheduled end-of-period reference, not measured joints.
        plan, submitted_at, submission_id = (
            (
                self.pending[0],
                self.pending[1].submitted_at_s,
                self.pending[1].submission_id,
            )
            if self.pending is not None
            else (self.scheduler.active, self.active_submitted_at, self.active_id)
        )
        origin = (
            submitted_at if plan is None or plan.start_at_s is None else plan.start_at_s
        )
        target = (
            self.hold_target.copy()
            if plan is None
            else plan.reference(now + 1 / self.policy.settings.control_hz - origin)
        )
        return target, {
            "execution_mode": "timed_trajectory",
            "arm_backend": getattr(self.body, "arm_backend", "trajectory"),
            "action_source": "submitted_trajectory_reference" if plan else "reset_hold",
            "submission_id": submission_id,
            "submitted_at_monotonic_s": submitted_at,
            "trajectory_start_at_monotonic_s": origin,
            "reference_at_monotonic_s": now + 1 / self.policy.settings.control_hz,
            **({} if plan is None else plan.metadata),
        }

    def operator_target(self, current, target, metadata):
        from lia_policies.pi05_single_franka.rtc import TimedPlan
        from .pi05_single_franka import _model_trajectory

        if self.pending is not None:
            return False
        plan = TimedPlan(
            np.array([0.0, 1 / self.policy.settings.control_hz]),
            np.array([current, target]),
            0.02,
            metadata,
        )
        if self.cancelled():
            raise RuntimeError("cancelled before operator trajectory submission")
        trajectory = _model_trajectory(self.body, plan)
        submitted = self.body.submit_trajectory(
            self.session, trajectory, start_delay_s=plan.lead_time_s
        )
        self.pending = plan, submitted
        self.log(
            {
                "event": "trajectory_submitted",
                **metadata,
                **asdict(submitted),
                "positions": plan.positions,
                "time_from_start_s": plan.times + plan.lead_time_s,
            }
        )
        self.poll()
        return True

    def resume_policy(self):
        from lia_policies.pi05_single_franka.rtc import RtcController

        self.policy.invalidate()
        if self.rtc_reference is not None:
            self.rtc_reference.clear()
        self.rtc_request_pending = False
        self.hold_target = self.scheduler.active.positions[-1].copy()
        self.scheduler = RtcController(
            self.policy.settings,
            self.body.info.action_space,
            started_at=time.monotonic(),
            align_source_time=True,
        )


class _InterventionExecution:
    def __init__(self, body, policy, log, cancelled):
        if not all(
            callable(getattr(body, name, None))
            for name in (
                "request_control_mode",
                "control_mode_ready",
                "submit_joint_target",
                "joint_target_applied",
            )
        ):
            raise ValueError("GELLO training requires the expo_intervention embodiment")
        self.body, self.policy, self.log, self.cancelled = body, policy, log, cancelled
        self.delegate = _TimedExecution(body, policy, log, cancelled)
        self.backend = "policy"
        self.switching = None

    @property
    def pending(self):
        return self.switching if self.switching is not None else self.delegate.pending

    @property
    def scheduler(self):
        return self.delegate.scheduler

    def _switch(self, destination):
        if self.cancelled():
            raise RuntimeError("cancelled before EXPO controller handoff")
        self.body.request_control_mode(destination)
        self.switching = destination
        self.switch_started = time.monotonic()
        self.log({"event": "controller_handoff_started", "to": destination})

    def poll(self):
        if self.switching is not None:
            if not self.body.control_mode_ready():
                if time.monotonic() - self.switch_started > 0.5:
                    raise TimeoutError("EXPO controller handoff timed out")
                return
            destination = self.switching
            self.switching = None
            self.backend = destination
            if destination == "gello":
                self.delegate = JointTargetExecution(
                    self.body, self.policy, self.log, self.cancelled
                )
                current = np.asarray(self.body.get_observation().state["joint_pos"])
                self.delegate.operator_target(
                    current, self.hold_target, self.hold_metadata
                )
            else:
                self.delegate = _TimedExecution(
                    self.body, self.policy, self.log, self.cancelled
                )
            self.log({"event": "controller_handoff_confirmed", "to": destination})
        else:
            self.delegate.poll()

    def operator_hold_ready(self, target, metadata):
        if self.backend == "gello":
            return self.pending is None
        self.hold_target = np.asarray(target).copy()
        self.hold_metadata = metadata
        self._switch("gello")
        return False

    def operator_target(self, current, target, metadata):
        if self.switching is not None:
            return False
        if self.backend != "gello" and metadata["control_source"] == "human":
            raise RuntimeError("human targets require native GELLO impedance")
        return self.delegate.operator_target(current, target, metadata)

    def resume_policy(self):
        if self.backend != "gello" or self.pending is not None:
            raise RuntimeError("confirm GELLO hold before resuming policy")
        self.policy.invalidate()
        self.hold_target = self.delegate.reference()[0]
        self._switch("policy")
        return False

    def policy_ready(self):
        return self.switching is None and self.backend == "policy"

    def action(self, observation):
        if not self.policy_ready():
            raise RuntimeError("policy controller is not ready")
        return self.delegate.action(observation)

    def reference(self):
        if self.switching is not None:
            return self.hold_target.copy(), {
                "execution_mode": "controller_handoff",
                "action_source": "confirmed_hold_reference",
                "control_transition": self.switching,
            }
        return self.delegate.reference()


class OperatorDiscardedEpisode(RuntimeError):
    pass


class RtcRollout(Rollout):
    def __init__(
        self,
        *args,
        policy_factory=Pi05SingleFrankaPolicy,
        operator_input=None,
        review_assisted=None,
        recover=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if self.mode != "train" or self.terminal_judge is None:
            raise ValueError(
                "local RTC requires train mode and a terminal reward judge"
            )
        self.execution_mode = self.options.get("execution_mode", "step")
        self.operator_input = operator_input
        self.review_assisted = review_assisted
        self.recover = recover
        self.stop_confirmed = False
        self.stop_error = None
        self.human_assisted = False
        self.retention = None
        self._discard_home_requested = False
        steps = self.options.get("episode_steps", 400)
        assisted_steps = self.options.get("assisted_episode_steps", steps)
        maximum_steps = (
            round(120 * self.body.info.control_hz)
            if self.model_settings is not None
            else 1200
        )
        if (
            type(steps) is not int
            or type(assisted_steps) is not int
            or not 1 <= steps <= assisted_steps <= maximum_steps
        ):
            raise ValueError(
                "RTC episode limits must satisfy 1 <= autonomous <= assisted "
                f"<= {maximum_steps} control steps"
            )
        if operator_input is not None and self.execution_mode != "timed_trajectory":
            raise ValueError("GELLO handoff requires timed trajectory execution")
        if self.execution_mode not in ("step", "timed_trajectory"):
            raise ValueError("unsupported EXPO execution_mode")
        if self.execution_mode == "timed_trajectory":
            from lia_robots.core.trajectory_execution import TimedTrajectoryControl

            if self.options["policy"].get("speed_scale", 1.0) != 1.0:
                raise ValueError(
                    "EXPO 20 Hz replay requires speed_scale=1; use deploy.py for slowed validation"
                )
            if "timed_trajectory" not in self.body.info.capabilities or not isinstance(
                self.body, TimedTrajectoryControl
            ):
                raise ValueError("embodiment does not declare timed_trajectory support")
        self.policy_factory = policy_factory
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.thread = self.mailbox = None
        self.inference_stream = None
        self.rtc_stream_protocol = None
        self.status = "idle"
        self.error = None
        self.discard_reason = None
        self.rows = []
        self.episode_id = None
        self.inference_events = Queue(maxsize=8)
        self._inference_recording_error = None

    def _record_inference(self, event):
        try:
            self.inference_events.put_nowait(event)
        except Full as error:
            self._inference_recording_error = RuntimeError(
                "EXPO inference recording buffer exhausted"
            )
            raise self._inference_recording_error from error

    def _flush_inferences(self):
        if self._inference_recording_error is not None:
            raise self._inference_recording_error
        for _ in range(self.inference_events.maxsize):
            try:
                event = self.inference_events.get_nowait()
            except Empty:
                return
            self.log(event)

    def _base(self, operation, **fields):
        return super().handle(
            {"operation": operation, "env_id": "single_franka_cap", **fields}
        )

    def _observe_operator(self, intervention, sample):
        intervention.observe(sample)
        self.human_assisted = self.human_assisted or intervention.assisted
        extended = self.options.get("assisted_episode_steps", self.episode_steps)
        if intervention.assisted and self.episode_steps < extended:
            seconds = extended / self.cfg.control_hz
            self.terminal_judge.extend_episode(seconds)
            self.episode_steps = extended
            self.log(
                {
                    "event": "episode_extended",
                    "max_steps": extended,
                    "max_seconds": seconds,
                }
            )
            print(
                f"人工接管：本回合总时限延长至 {seconds:g} 秒；完成后踩 B 结束。",
                flush=True,
            )

    def _before_terminal_judge(self):
        if not self.human_assisted or self.review_assisted is None:
            return
        self.terminal_judge.freeze()
        choice = self.review_assisted()
        if self.cancel.is_set():
            raise RuntimeError("assisted episode review cancelled; no replay")
        if choice not in ("keep", "discard", "discard_home"):
            raise ValueError("invalid assisted episode retention choice")
        self.retention = {
            "source": "human_review",
            "choice": choice,
            "resolved_at_ns": time.time_ns(),
        }
        self.log(
            {
                "event": "expo_episode_retention",
                "episode_id": self.episode_id,
                **self.retention,
            }
        )
        if choice != "keep":
            self._discard_home_requested = choice == "discard_home"
            raise OperatorDiscardedEpisode("operator discarded assisted episode")

    def take_discard_home_request(self):
        requested = self._discard_home_requested
        self._discard_home_requested = False
        return requested

    def _run(self, policy):
        deadline = time.monotonic()
        execution = None
        try:
            execution = (
                (
                    _InterventionExecution
                    if self.operator_input is not None
                    else _TimedExecution
                )(self.body, policy, self.log, self.cancel.is_set)
                if self.execution_mode == "timed_trajectory"
                else None
            )
            intervention = None
            if self.operator_input is not None:
                from .expo_intervention import Intervention

                intervention = Intervention(self.operator_input, execution, self.log)
                self.log({"event": "operator_input", **self.operator_input.identity})
            while not self.cancel.is_set():
                self._flush_inferences()
                if execution is not None:
                    execution.poll()
                operator_sample = self.operator_input.poll() if intervention else None
                if intervention is not None:
                    self._observe_operator(intervention, operator_sample)
                self.finish_requested = bool(
                    intervention and intervention.mode == "ending"
                )
                packet = self._base("get_observation")
                with self.lock:
                    if self.rows:
                        self.rows[-1].update(
                            rewards=packet["reward"],
                            masks=packet["mask"],
                            dones=packet["done"],
                            next_observations=packet["observation"],
                        )
                if packet["done"]:
                    if execution is not None and execution.pending is not None:
                        raise RuntimeError(
                            "episode ended with an unconfirmed control command or handoff; no replay"
                        )
                    with self.lock:
                        intervals = np.diff([row["source_time"] for row in self.rows])
                        provenance = dict(
                            getattr(self.terminal_judge, "provenance", {})
                        )
                        for row in self.rows:
                            row["action_metadata"]["reward_provenance"] = provenance
                            if self.retention is not None:
                                row["action_metadata"]["episode_retention"] = dict(
                                    self.retention
                                )
                        self.result = {
                            "success": packet["success"],
                            "human_assisted": bool(
                                intervention and intervention.assisted
                            ),
                            "reward_provenance": provenance,
                            "reward_events": packet["reward_events"],
                            "control_timing": {
                                name: float(np.percentile(intervals, p))
                                if len(intervals)
                                else None
                                for name, p in (
                                    ("median_step_s", 50),
                                    ("p95_step_s", 95),
                                    ("max_step_s", 100),
                                )
                            },
                        }
                    break
                source_time = self.body.clock.now_ns() / 1e9
                if execution is None:
                    action = policy.act(self.last).actions[0]
                    sent = self._base("step", action=action.data)["action"]
                    metadata = action.meta
                else:
                    sent, metadata = (
                        intervention.tick(self.last, operator_sample)
                        if intervention
                        else execution.action(self.last)
                    )
                    self.step_source_times.append(source_time)
                    self._pending_after = self.last
                    self.steps += 1
                    self.log(
                        {
                            "event": "expo_trajectory_sample",
                            "reference_action": sent,
                            "metadata": metadata,
                        }
                    )
                metadata = {
                    **metadata,
                    "state_time": self.last.state_time,
                    "image_times": dict(self.last.image_times),
                }
                with self.lock:
                    self.rows.append(
                        dict(
                            observations=packet["observation"],
                            actions=sent,
                            is_hil=metadata.get("control_source") == "human",
                            source_time=source_time,
                            action_metadata=metadata,
                        )
                    )
                deadline += 1 / self.cfg.control_hz
                remaining = deadline - time.monotonic()
                if remaining < -1 / self.cfg.control_hz:
                    raise TimeoutError(
                        f"local control loop missed a full {1000 / self.cfg.control_hz:.1f} ms period"
                    )
                self.cancel.wait(max(0, remaining))
            if self.cancel.is_set():
                raise RuntimeError("local RTC episode cancelled; no replay")
        except (UnknownRewardOutcome, OperatorDiscardedEpisode) as error:
            with self.lock:
                if execution is not None and execution.pending is not None:
                    self.error = "unknown reward with an unconfirmed control command or handoff; no replay"
                else:
                    self.discard_reason = str(error)
        except BaseException as error:
            with self.lock:
                self.error = str(error)
        finally:
            self._confirm_stop()
            for cleanup in (
                self._close_inference_stream,
                policy.close,
                self.terminal_judge.close,
                self._flush_inferences,
            ):
                try:
                    cleanup()
                except BaseException as error:
                    with self.lock:
                        self.error = self.error or str(error)
            with self.lock:
                if self.cancel.is_set():
                    self.error = self.error or "local RTC episode cancelled; no replay"
                if self.error:
                    self._discard_home_requested = False
                    self.status = "error"
                elif self.discard_reason:
                    self.rows, self.result = [], None
                    self.status = "discarded"
                else:
                    self.status = "done"
            if self.error:
                self._record_abort()
                print(
                    f"EXPO 本回合中止，不进入 replay：{self.error}"
                    + ("；连接保留，等待人工准备。" if self.recover else ""),
                    file=sys.stderr,
                    flush=True,
                )
            elif self.discard_reason:
                print(
                    "本回合已丢弃，不进入 replay；等待人工准备下一轮。",
                    flush=True,
                )

    def _confirm_stop(self):
        try:
            self.body.stop()
        except Exception as error:
            self.stop_confirmed = False
            self.stop_error = str(error)
            self.error = self.error or self.stop_error
        else:
            self.stop_confirmed = True
            self.stop_error = None

    def _record_abort(self):
        event = dict(
            event="expo_episode_aborted",
            episode_id=self.episode_id,
            error=self.error,
            stop_confirmed=self.stop_confirmed,
            stop_error=self.stop_error,
            excluded_from_replay=True,
        )
        try:
            self.log(event)
        except Exception as error:
            print(
                f"EXPO 异常记录写入失败：{error}; {event}", file=sys.stderr, flush=True
            )

    def _await_stopped(self, *, prompt=False):
        while prompt or not self.stop_confirmed:
            self.recover(self.error, self.stop_confirmed, self.stop_error)
            prompt = False
            self._confirm_stop()
            self._record_abort()

    def handle(self, request):
        operation = request.get("operation")
        if operation == "create_env":
            protocol = request.get("rtc_guidance_protocol")
            stream_protocol = request.get("rtc_stream_protocol")
            if stream_protocol not in (None, 1) or (
                (stream_protocol == 1) != bool(self.options.get("inference_stream_uri"))
            ):
                raise ValueError(
                    "actor stream requires the matching inference_stream_uri configuration"
                )
            if stream_protocol == 1 and self.model_settings is None:
                raise ValueError("duplex inference requires the Sharpa profile")
            if stream_protocol == 1 and request.get("rtc_fixed_prefix_steps") != 10:
                raise ValueError("stream must declare the trained 10-step prefix")
            if (
                self.model_settings is not None
                and request.get("rtc_prefix_protocol") != 1
            ):
                raise ValueError("Sharpa EXPO requires trained clean-prefix protocol 1")
            if protocol not in (None, 1):
                raise ValueError("unsupported RTC guidance protocol")
            if protocol == 1 and self.execution_mode != "timed_trajectory":
                raise ValueError("original RTC requires timed trajectory references")
            budget = request.get("rtc_inference_budget_s", 0.3)
            if (
                not isinstance(budget, (int, float))
                or not np.isfinite(budget)
                or not 0 < budget <= 1
            ):
                raise ValueError("RTC inference budget must be in (0, 1] seconds")
            response = super().handle(request)
            self.rtc_guidance_protocol = protocol
            self.rtc_inference_budget_s = budget
            self.rtc_stream_protocol = stream_protocol
            if stream_protocol is not None:
                response["rtc_stream_protocol"] = stream_protocol
            if protocol is not None:
                response["rtc_guidance_protocol"] = protocol
            return response
        if not self.created or request.get("env_id") != "single_franka_cap":
            raise ValueError("create the contracted environment first")
        if operation == "reset":
            if self.status not in ("idle", "acknowledged"):
                raise RuntimeError("previous RTC episode must be consumed before reset")
            if "rtc_inference_budget_s" in request:
                budget = request["rtc_inference_budget_s"]
                if (
                    getattr(self, "rtc_guidance_protocol", None) != 1
                    or isinstance(budget, bool)
                    or not isinstance(budget, (int, float))
                    or not np.isfinite(budget)
                    or not 0 < budget <= 1
                ):
                    raise ValueError("invalid RTC inference budget refresh")
                self.rtc_inference_budget_s = budget
            if self.thread is not None:
                self.thread.join(timeout=2)
                if self.thread.is_alive():
                    raise RuntimeError("previous control worker did not finish")
            self.cancel.clear()
            epoch = request.get("rtc_stream_epoch")
            if self.rtc_stream_protocol == 1 and (
                not isinstance(epoch, dict)
                or set(epoch) != {"episode_id", "policy_version", "policy_run_id"}
                or not isinstance(epoch["episode_id"], str)
                or not epoch["episode_id"]
                or type(epoch["policy_version"]) is not int
                or epoch["policy_version"] < 0
                or not isinstance(epoch["policy_run_id"], str)
                or not epoch["policy_run_id"]
            ):
                raise ValueError("invalid inference stream episode or policy identity")
            while True:
                try:
                    response = self._base("reset")
                    if self.operator_input is not None:
                        self.operator_input.reset()
                    break
                except Exception as error:
                    if self.recover is None:
                        raise
                    self.error = str(error)
                    self._confirm_stop()
                    self._record_abort()
                    self._await_stopped(prompt=True)
            settings = self.model_settings or SingleFrankaConfig(
                **self.options["policy"]
            )
            metadata = {
                "contract": dict(
                    contract_version=2,
                    config=settings.config_name,
                    checkpoint=settings.checkpoint_ref,
                    asset_id=settings.asset_id,
                    physical_action_dim=7,
                    action_dim=32,
                    action_horizon=50,
                    pi05=True,
                    discrete_state_input=True,
                    prompt_source="dataset.meta/tasks.jsonl",
                    prompt_sha256=hashlib.sha256(settings.prompt.encode()).hexdigest(),
                )
            }
            if getattr(self, "rtc_guidance_protocol", None) == 1:
                metadata.update(
                    rtc_guidance_protocol=1,
                    rtc_inference_budget_s=self.rtc_inference_budget_s,
                )
            if self.model_settings is not None:
                metadata["contract"] = settings.service_contract
                metadata["rtc_prefix_protocol"] = 1
            if self.rtc_stream_protocol == 1:
                metadata["rtc_fixed_prefix_steps"] = 10
            self.mailbox = ExpoInferenceMailbox(metadata)
            policy = self.policy_factory(
                self.body.info,
                client=self.mailbox,
                config=settings,
                source_now=lambda: self.body.clock.now_ns() / 1e9,
                on_inference=self._record_inference,
                cancelled=self.cancel.is_set,
            )
            policy.reset(Scene("single_franka_cap", self.prompt))
            self.episode_id = (
                epoch["episode_id"]
                if self.rtc_stream_protocol == 1
                else uuid.uuid4().hex
            )
            self.rows, self.result, self.error = [], None, None
            self.stop_confirmed, self.stop_error = False, None
            self.discard_reason = None
            self.human_assisted = False
            self.retention = None
            self.cancel.clear()
            self.status = "running"
            if self.rtc_stream_protocol == 1:
                from lia_policies.pi05_single_franka.expo_stream import ExpoStream
                from .expo_stream_images import StreamImages

                try:
                    self.inference_stream = ExpoStream(
                        self.options["inference_stream_uri"],
                        self.mailbox,
                        self.contract,
                        epoch,
                        self._stream_observation,
                        log=self._record_inference,
                        image_encoder=StreamImages(),
                    )
                except BaseException:
                    policy.close()
                    self.status = "error"
                    self.body.stop()
                    raise
            context = copy_context()
            self.thread = threading.Thread(
                target=lambda: context.run(self._run, policy),
                name="expo-local-control",
                daemon=True,
            )
            self.thread.start()
            return {**response, "episode_id": self.episode_id}
        if operation == "rtc_poll":
            with self.lock:
                state = dict(
                    episode_id=self.episode_id,
                    state=self.status,
                    error=self.error,
                    stop_confirmed=self.stop_confirmed,
                    stop_error=self.stop_error,
                    **({"episode_recovery_protocol": 1} if self.recover else {}),
                    discard_reason=self.discard_reason,
                    count=len(self.rows),
                    episode_encodings=(
                        [ENCODING]
                        if os.environ.get("EXPO_RTC_COMPACT_EPISODES", "1") != "0"
                        else []
                    ),
                )
            state["inference"] = (
                self.mailbox.poll()
                if self.mailbox is not None
                and state["state"] == "running"
                and self.rtc_stream_protocol is None
                else None
            )
            return state
        if operation == "rtc_latest_observation":
            if self.status != "running":
                raise RuntimeError(
                    "latest editor observation requires an active episode"
                )
            raw = self.body.get_observation()
            return dict(
                observation=self._model_observation(raw),
                source_state_time_s=raw.state_time,
            )
        if request.get("episode_id") != self.episode_id:
            raise ValueError("RTC episode identity mismatch")
        if operation == "rtc_abort_ack":
            if self.recover is None or self.status != "error":
                raise RuntimeError(
                    "only a failed recoverable episode can be acknowledged"
                )
            if self.thread is not None:
                self.thread.join(timeout=2)
                if self.thread.is_alive():
                    raise RuntimeError("failed control worker has not stopped")
            self._await_stopped()
            with self.lock:
                self.rows, self.result = [], None
                self.status = "acknowledged"
            return {"accepted": True, "stop_confirmed": True}
        if operation == "rtc_result":
            if self.rtc_stream_protocol == 1:
                raise ValueError("negotiated stream owns inference results")
            return {
                "accepted": self.mailbox.deliver(
                    request["request_id"],
                    request["actions"],
                    request.get("rtc_guidance"),
                )
            }
        if operation == "rtc_episode":
            with self.lock:
                if self.status != "done":
                    raise RuntimeError(
                        "only confirmed complete episodes can enter replay"
                    )
                offset = request["offset"]
                if type(offset) is not int or not 0 <= offset <= len(self.rows):
                    raise ValueError("invalid episode page offset")
                encoding = request.get("encoding")
                if encoding not in (None, ENCODING):
                    raise ValueError("unsupported RTC episode encoding")
                payload = (
                    encode_page(self.rows[offset : offset + PAGE_STEPS])
                    if encoding == ENCODING
                    else {"transitions": self.rows[offset : offset + 8]}
                )
                return dict(
                    episode_id=self.episode_id,
                    offset=offset,
                    total=len(self.rows),
                    **payload,
                    **self.result,
                )
        if operation in ("rtc_ack", "rtc_discard_ack"):
            with self.lock:
                expected = "discarded" if operation == "rtc_discard_ack" else "done"
                if self.status != expected:
                    raise RuntimeError("episode was already consumed or incomplete")
                self.status = "acknowledged"
            return {"accepted": True}
        raise ValueError("local RTC does not accept remote per-step motion commands")

    def _stream_observation(self):
        raw = self.body.get_observation()
        return dict(
            observation=self._model_observation(raw),
            source_state_time_s=raw.state_time,
            source_image_time_s=min(raw.image_times.values()),
        )

    def _close_inference_stream(self):
        stream, self.inference_stream = self.inference_stream, None
        if stream is not None:
            stream.close()

    def close(self):
        self.cancel.set()
        if self.mailbox is not None:
            self.mailbox.close()
        self._close_inference_stream()
        if self.thread is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                try:
                    self.body.stop()
                finally:
                    self.body.close()
                raise RuntimeError("RTC worker still finishing; robot stop requested")
        super().close()

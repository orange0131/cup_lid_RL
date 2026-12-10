"""Local handoff between policy trajectories, GELLO, and a confirmed hold."""

import time

import numpy as np


class Intervention:
    def __init__(self, source, execution, log):
        self.source, self.execution, self.log = source, execution, log
        self.mode = "policy"
        self.epoch = 0
        self.assisted = self.finish_requested = False
        cfg = source.config.left
        self.scale = np.asarray(cfg.joint_sensitivity)
        self.travel = np.asarray(cfg.max_relative_delta)
        space = execution.body.info.action_space
        self.hand_dim = len(space.low) - 7
        if self.hand_dim not in (0, 22):
            raise ValueError(
                "GELLO supports a seven-joint arm with an optional 22-joint Sharpa hand"
            )
        if self.hand_dim and not callable(getattr(source, "hand_sample", None)):
            raise ValueError(
                "Sharpa intervention requires a named, timestamped glove input"
            )
        hz = execution.body.info.control_hz
        margin = np.asarray(cfg.joint_limit_margin)
        self.lower, self.upper = (
            np.asarray(space.low)[:7] + margin,
            np.asarray(space.high)[:7] - margin,
        )
        self.step = (
            np.minimum(
                np.asarray(space.semantics.max_step)[:7],
                source.config.max_target_velocity / hz,
            )
            * 0.9
        )
        self.goal_velocity_limit = (
            float(np.min(self.step) * hz)
            if getattr(execution.body, "teleop_backend", None) == "streaming_impedance"
            else None
        )
        if (
            any(
                v.shape != (7,) or not np.isfinite(v).all()
                for v in (self.scale, self.travel, self.lower, self.upper, self.step)
            )
            or np.any(self.lower >= self.upper)
            or np.any(self.step <= 0)
        ):
            raise ValueError("invalid GELLO mapping or device limits")
        if self.hand_dim:
            self.hand_lower, self.hand_upper = (
                np.asarray(space.low)[7:],
                np.asarray(space.high)[7:],
            )
            self.hand_step = (
                np.minimum(
                    np.asarray(space.semantics.max_step)[7:],
                    source.config.max_target_velocity / hz,
                )
                * 0.9
            )

    def _hold(self, desired):
        self.execution.policy.invalidate()
        self.mode, self.desired = "acquiring", desired
        self.epoch += 1
        self.hold = None
        self.settled_samples = 0
        self.started = time.monotonic()
        self.log(
            {"event": "control_handoff", "to": desired, "control_epoch": self.epoch}
        )

    def observe(self, sample):
        _, _, events, down = sample
        presses = {key for key, edge in events if edge == "pressed"}
        if "finish" in presses:
            self.finish_requested = True
            if self.mode != "ending":
                self._hold("ending")
        elif not self.finish_requested:
            if "takeover" in presses:
                for key, edge in events:
                    if (key, edge) != ("takeover", "pressed"):
                        continue
                    current = self.desired if self.mode == "acquiring" else self.mode
                    desired = "hold" if current == "human" else "human"
                    if desired == "human":
                        self.assisted = True
                    if self.mode == "acquiring":
                        self.desired = desired
                    else:
                        self._hold(desired)
            elif "resume" in presses and "takeover" not in down and self.mode == "hold":
                ready = self.execution.resume_policy()
                self.mode = "resuming" if ready is False else "policy"
                self.epoch += 1
                self.log(
                    {
                        "event": "control_handoff",
                        "to": "policy",
                        "control_epoch": self.epoch,
                    }
                )

    def tick(self, observation, sample):
        qg, stamp, _, _ = sample
        q = np.asarray(observation.state["joint_pos"], dtype=float)
        if self.mode == "resuming" and self.execution.policy_ready():
            self.mode = "policy"
            self.log(
                {
                    "event": "control_handoff_confirmed",
                    "to": "policy",
                    "control_epoch": self.epoch,
                }
            )
            print("EXPO 控制模式：policy", flush=True)
        if self.mode == "policy":
            sent, metadata = self.execution.action(observation)
            return sent, {
                **metadata,
                "control_source": "policy",
                "control_epoch": self.epoch,
            }
        if self.mode == "acquiring":
            if self.hold is None and self.execution.pending is None:
                self.hold = q.copy()
                self.hold_source_time = observation.state_time
                self.execution.operator_target(
                    q, q, {"control_source": "handoff", "control_epoch": self.epoch}
                )
            elif self.hold is not None and self.execution.pending is None:
                if (
                    observation.state_time > self.hold_source_time
                    and np.max(np.abs(q - self.hold)) <= 0.02
                    and np.max(np.abs(q - self.previous)) <= 0.005
                ):
                    self.settled_samples += 1
                else:
                    self.settled_samples = 0
                if self.settled_samples >= 2 and self.execution.operator_hold_ready(
                    self.hold,
                    {"control_source": "handoff", "control_epoch": self.epoch},
                ):
                    self.mode = self.desired
                    if self.mode == "human":
                        self.robot_anchor, self.gello_anchor = q[:7].copy(), qg.copy()
                    self.log(
                        {
                            "event": "control_handoff_confirmed",
                            "to": self.mode,
                            "control_epoch": self.epoch,
                        }
                    )
                    print(f"EXPO 控制模式：{self.mode}", flush=True)
            self.previous = q.copy()
            if time.monotonic() - self.started > 1.0:
                raise TimeoutError(
                    "operator handoff hold was not confirmed within 1 second"
                )
        if self.mode == "human":
            delta = np.clip(
                (qg - self.gello_anchor) * self.scale, -self.travel, self.travel
            )
            desired = np.clip(self.robot_anchor + delta, self.lower, self.upper)
            self.execution.scheduler.check(q, time.monotonic())
            target = (
                desired
                if self.goal_velocity_limit is not None
                else q[:7] + np.clip(desired - q[:7], -self.step, self.step)
            )
            hand_metadata = {}
            if self.hand_dim:
                hand, hand_stamp = self.source.hand_sample()
                if (
                    hand.shape != (22,)
                    or not np.isfinite(hand).all()
                    or np.any(hand < self.hand_lower)
                    or np.any(hand > self.hand_upper)
                ):
                    raise ValueError(
                        "glove target is outside the Sharpa joint contract"
                    )
                target = np.r_[
                    target,
                    q[7:] + np.clip(hand - q[7:], -self.hand_step, self.hand_step),
                ]
                hand_metadata = dict(
                    glove_source_time_s=hand_stamp, glove_target=hand.tolist()
                )
            self.execution.operator_target(
                q,
                target,
                {
                    "control_source": "human",
                    "control_epoch": self.epoch,
                    "gello_sample_monotonic_s": stamp,
                    "gello_joints": qg.tolist(),
                    "gello_target_unlimited": desired.tolist(),
                    **(
                        {"joint_goal_velocity_limit": self.goal_velocity_limit}
                        if self.goal_velocity_limit is not None
                        else {}
                    ),
                    **hand_metadata,
                },
            )
        elif self.mode in ("hold", "ending"):
            if np.max(np.abs(q - self.hold)) > 0.02:
                raise RuntimeError("operator hold drifted beyond tolerance")
        sent, metadata = self.execution.reference()
        return sent, {
            **metadata,
            "control_source": "acquiring" if self.mode == "resuming" else self.mode,
            "control_epoch": self.epoch,
        }


class JointTargetExecution:
    def __init__(self, body, policy, log, cancelled, *, enforce_runtime_limit=True):
        self.body, self.policy, self.log, self.cancelled = body, policy, log, cancelled
        self.enforce_runtime_limit = enforce_runtime_limit
        self.pending = None
        self.target = np.asarray(body.get_observation().state["joint_pos"]).copy()
        self.metadata = {}
        self.scheduler = self
        self.started = time.monotonic()
        self.diverged = None

    def poll(self):
        if self.pending is None:
            if self.metadata.get("control_source") == "handoff":
                if self.cancelled():
                    raise RuntimeError("cancelled before GELLO hold renewal")
                renew = getattr(self.body, "renew_joint_target", None)
                if renew is not None:
                    renew()
            return
        applied = self.body.joint_target_applied()
        if applied:
            self.log({"event": "joint_target_applied", **self.metadata})
            self.pending = None
        elif time.monotonic() - self.pending > 0.1:
            raise TimeoutError("GELLO joint target was not acknowledged within 100 ms")

    def check(self, current, now):
        settings = self.policy.settings
        if self.enforce_runtime_limit and now - self.started > settings.max_runtime_s:
            raise TimeoutError("GELLO maximum runtime exceeded")
        reference = (
            self.reference()[0]
            if "joint_goal_velocity_limit" in self.metadata
            else self.target
        )
        if np.max(np.abs(current - reference)) > settings.track_error:
            self.diverged = now if self.diverged is None else self.diverged
            if now - self.diverged > settings.track_hold_s:
                raise RuntimeError(
                    "measured arm persistently diverged from the GELLO target"
                )
        else:
            self.diverged = None

    def operator_target(self, current, target, metadata):
        if self.pending is not None:
            return False
        if self.cancelled():
            raise RuntimeError("cancelled before GELLO joint target submission")
        self.body.submit_joint_target(
            target,
            hold=metadata["control_source"] == "handoff",
            **(
                {"velocity_limit": metadata["joint_goal_velocity_limit"]}
                if "joint_goal_velocity_limit" in metadata
                else {}
            ),
        )
        self.target = np.asarray(target).copy()
        self.pending = time.monotonic()
        self.metadata = {**metadata, "submitted_at_monotonic_s": self.pending}
        self.log(
            {"event": "joint_target_submitted", "target": self.target, **self.metadata}
        )
        self.poll()
        return True

    def operator_hold_ready(self, target, metadata):
        return self.pending is None

    def reference(self):
        reference = self.target.copy()
        detail = {}
        if "joint_goal_velocity_limit" in self.metadata:
            feedback = self.body.joint_target_feedback()
            reference[:7] = feedback["reference_position"]
            detail = dict(
                action_source="controller_joint_reference",
                submitted_joint_goal=self.target.tolist(),
                arm_controller=feedback,
            )
        return reference, {
            **self.metadata,
            "execution_mode": getattr(self.body, "teleop_backend", "gello_impedance"),
            "action_source": "submitted_joint_target",
            "target_acknowledged": self.pending is None,
            **detail,
        }

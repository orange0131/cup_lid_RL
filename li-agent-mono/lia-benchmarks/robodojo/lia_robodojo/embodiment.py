"""Inspect's benchmark-specific body and world, preserving official native actions."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import uuid
import time

from lia_workbench.record.contracts import RecordJournal
from lia_workbench.record.codec import encode

import numpy as np
from inspect_robots import (
    Action,
    ActionSemantics,
    Box,
    CameraSpec,
    EmbodimentInfo,
    Observation,
    ObservationSpace,
    Scene,
    StateField,
    StateSpec,
    StepResult,
)
from inspect_robots.errors import EmbodimentFault, SafetyAbort
from inspect_robots.registry import embodiment

from .client import WorkerClient
from .configuration import RunConfig, bridge_identity
from .contracts import ACTION_LABELS, STATE_SHAPES, check_image_integrity, native_action
from .benchmark import describe_native
from .synthetic import synthetic_description


class NativeBoundsApprover:
    """Reject invalid native targets; do not alter official policy actions."""

    def __init__(self, space: Box):
        self.space = space

    def review(self, action: Action, store: dict) -> Action:
        try:
            native_action(action.data, self.space.low, self.space.high)
        except (ValueError, TypeError) as exc:
            raise SafetyAbort(str(exc)) from exc
        return action


class RoboDojoEmbodiment:
    def __init__(
        self,
        config: RunConfig,
        *,
        run_dir: str | Path | None = None,
        worker_log: str | Path | None = None,
        journal: RecordJournal | None = None,
    ):
        self.journal = journal
        self.observation_id = None
        self._ingress = 0
        self.config = config.resolved()
        self.description = (
            synthetic_description()
            if config.synthetic
            else describe_native(
                config.source_root, config.task, config.runtime_profile
            )
        )
        self.run_id = config.run_id or uuid.uuid4().hex
        self.config = replace(self.config, run_id=self.run_id)
        self.run_dir = (
            Path(run_dir) if run_dir else Path(self.config.output_root) / self.run_id
        )
        self.client = WorkerClient(
            self.config,
            self.run_dir / "native",
            Path(worker_log) if worker_log else self.run_dir / "worker.log",
        )
        self._episode = None
        self._step = 0
        self._terminal = True
        self._closed = False
        self.last_reset_metadata = None
        self.last_outcome = None
        self.last_error = None
        self.bridge = bridge_identity()
        self.runtime = None
        low, high = (
            np.array(self.description["low"]),
            np.array(self.description["high"]),
        )
        space = Box(
            (14,),
            low,
            high,
            ActionSemantics(
                "joint_pos", gripper="continuous", dim_labels=ACTION_LABELS
            ),
        )
        fields = tuple(
            StateField(
                k,
                v,
                "per_dimension: arm rad, gripper normalized_native"
                if k == "joint_target_state"
                else "m+quat_wxyz (native world)"
                if "pose" in k
                else ("normalized_native" if "ee_joint" in k else "rad"),
            )
            for k, v in STATE_SHAPES.items()
        )
        cameras = tuple(
            CameraSpec(k, shape[0], shape[1], shape[2])
            for k, shape in self.description["cameras"].items()
        )
        self.info = EmbodimentInfo(
            "robodojo_dual_x5",
            space,
            ObservationSpace(cameras=cameras, state=StateSpec(fields)),
            control_hz=self.description["control_hz"],
            is_simulated=True,
            capabilities=frozenset(
                {"resettable", "auto_reset", "privileged_success", "renderable"}
            ),
            supported_setups=frozenset({"robodojo_saved_layout"}),
            supported_target_kinds=frozenset({"robodojo_native"}),
            environment_id="RoboDojo/" + config.task,
            environment_revision=self.description["identity"].get(
                "upstream_commit", "synthetic"
            ),
            docs="14D absolute joint targets: left 6 rad + native gripper [0,1], right 6 rad + gripper. "
            "One step executes one coordinated native policy action with official interpolation. "
            "Native gripper state may reflect the last control; state_sources identifies it. "
            "EE actions are unsupported. Reset selects Scene.metadata layout_id, independent of Inspect seed.",
        )

    def bind_task(self, envelope):
        if envelope.max_steps < self.description["step_limit"]:
            raise ValueError(
                "Inspect horizon must include the native task limit; use trace for shorter smoke checks"
            )

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        if self._closed:
            raise EmbodimentFault("RoboDojo embodiment is closed")
        if not self._terminal:
            self.client.call(
                "abort",
                episode=self._episode,
                reason="inspect_reset_before_native_terminal",
            )
        if self.journal is not None:
            self.journal.append(
                "episode_reset_requested",
                {
                    "scene_id": scene.id,
                    "seed": seed,
                    "metadata": encode(scene.metadata, self.journal),
                },
            )
        metadata = scene.metadata
        expected = {
            "task": self.config.task,
            "benchmark_seed": self.config.benchmark_seed,
        }
        if any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError(
                "scene task or benchmark seed differs from this native worker"
            )
        layout = metadata.get("layout_id")
        if type(layout) is not int or layout not in self.config.layout_ids:
            raise ValueError("scene must select a configured native saved-layout ID")
        self._episode = uuid.uuid4().hex
        self._step = 0
        try:
            desc = self.client.call("describe", startup=True)
            if any(
                desc[k] != self.description[k]
                for k in (
                    "low",
                    "high",
                    "cameras",
                    "step_limit",
                    "synthetic",
                    "identity",
                    "task",
                )
            ):
                raise ValueError(
                    "worker description differs from the declared Inspect contract"
                )
            self.runtime = desc.get("runtime", {"synthetic": self.config.synthetic})
            result = self.client.call(
                "reset",
                startup=True,
                episode=self._episode,
                layout_id=layout,
                inspect_seed=seed,
            )
            check_image_integrity(result)
        except Exception as exc:
            self.last_error = exc
            self.client.close()
            raise EmbodimentFault(f"RoboDojo reset failed: {exc}") from exc
        self.last_reset_metadata = result["metadata"]
        self._terminal = False
        self.last_outcome = None
        self.last_error = None
        observation = Observation(**result["observation"])
        self._record_observation(observation)
        return observation

    def step(self, action: Action) -> StepResult:
        if self._closed or self._terminal:
            raise EmbodimentFault("reset is required before a RoboDojo step")
        # Direct Embodiment callers get the same checks as the Approver and worker.
        native_action(
            action.data, self.info.action_space.low, self.info.action_space.high
        )
        operation = None
        if self.journal is not None:
            operation = self.journal.start_operation(
                {
                    "kind": "native_policy_action",
                    "episode_id": self._episode,
                    "step": self._step,
                    "layout_id": self.last_reset_metadata["layout_id"],
                    "action": encode(action, self.journal),
                    "mode": self.config.action_mode,
                },
                observation_id=self.observation_id,
            )
        try:
            result = self.client.call(
                "step",
                episode=self._episode,
                step=self._step,
                action=np.asarray(action.data, dtype=np.float64),
                mode=self.config.action_mode,
            )
            check_image_integrity(result)
            observation = Observation(**result["observation"])
            self._record_observation(observation, operation)
            if operation is not None:
                self.journal.complete_operation(
                    operation,
                    "succeeded",
                    {
                        "meaning": "native policy action completed",
                        "target_arrival": None,
                        "final_observation_id": self.observation_id,
                        "native_outcome": encode(result["outcome"], self.journal),
                    },
                )
        except BaseException as exc:
            self.last_error = exc
            self._terminal = True
            if operation is not None:
                self.journal.complete_operation(
                    operation,
                    "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                    {
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                        "target_arrival": None,
                        "execution_confirmed": False,
                        "physical_stop_confirmed": False,
                    },
                )
            if not isinstance(exc, Exception):
                raise
            raise EmbodimentFault(f"RoboDojo action failed: {exc}") from exc
        self._step += 1
        outcome = result["outcome"]
        self._terminal = outcome["complete"]
        self.last_outcome = outcome
        info = {
            **outcome,
            "run_id": self.run_id,
            "model_reference": self.config.model_reference,
            "task": self.config.task,
            "source": self.description["identity"],
            "reset": self.last_reset_metadata,
            "bridge": self.bridge,
            "runtime": self.runtime,
        }
        return StepResult(
            observation,
            reward=outcome["reward"],
            terminated=outcome["terminated"],
            truncated=outcome["truncated"],
            termination_reason=outcome["termination_reason"],
            info={"robodojo": info},
        )

    def _record_observation(self, observation, operation_id=None):
        if self.journal is None:
            return
        samples = {}
        payloads = {"native_state": (observation.state_time, observation.state)}
        for name, image in observation.images.items():
            image = np.ascontiguousarray(image)
            payloads[name] = (
                observation.image_times[name],
                {
                    "type": "ImageFrame",
                    "width": image.shape[1],
                    "height": image.shape[0],
                    "step": image.strides[0],
                    "encoding": "rgb8",
                    "data": image.tobytes(),
                },
            )
        for stream, (timestamp, payload) in payloads.items():
            sample_id = uuid.uuid4().hex
            self._ingress += 1
            self.journal.append(
                "sample",
                {
                    "sample_id": sample_id,
                    "sample": {
                        "stream": stream,
                        "clock_id": "robodojo:simulation:" + self._episode,
                        "source_time_ns": round(timestamp * 1e9),
                        "received_time_ns": time.monotonic_ns(),
                        "ingress_sequence": self._ingress,
                        "payload": encode(payload, self.journal),
                    },
                },
                operation_id=operation_id,
            )
            samples[stream] = sample_id
        observation_id = uuid.uuid4().hex
        self.journal.append(
            "observation",
            {
                "samples": samples,
                "episode_id": self._episode,
                "reset": encode(self.last_reset_metadata, self.journal),
                "state": encode(observation.state, self.journal),
                "instruction": observation.instruction,
                "extra": encode(observation.extra, self.journal),
            },
            observation_id=observation_id,
            operation_id=operation_id,
        )
        self.observation_id = observation_id

    def close(self):
        if self._closed:
            return
        try:
            if not self._terminal and self.client.process is not None:
                self.client.call("abort", episode=self._episode, reason="inspect_close")
        finally:
            try:
                self.client.close()
            finally:
                self._closed = True

    @property
    def worker_result(self) -> dict:
        """Diagnostic receipt; an unstarted or still running worker has no exit code."""
        return {
            "log": str(self.client.log_path),
            "exit_code": self.client.process.returncode
            if self.client.process
            else None,
        }

    def finish(self) -> dict:
        """Abort an unfinished native episode, release its process group, and return its receipt."""
        self.close()
        return self.worker_result


@embodiment("robodojo")
def robodojo(config: str = "data/benchmarks/robodojo/hold.yaml"):
    return RoboDojoEmbodiment(RunConfig.load(config))

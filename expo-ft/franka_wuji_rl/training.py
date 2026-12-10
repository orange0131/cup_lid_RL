"""One rollout thread, one learner owner; publish snapshots only between chunks."""
from dataclasses import dataclass, replace
from pathlib import Path
import threading
import uuid

import numpy as np

from .recording import append_metrics, save_episode
from .types import Episode, Verdict
from .client import FeedbackError


@dataclass(frozen=True)
class TrainingConfig:
    total_steps: int = 10000
    batch_size: int = 32
    utd_ratio: int = 1
    warmup_windows: int = 32
    updates_per_step: int = 1
    checkpoint_interval: int = 100
    success_only: bool = True

    def __post_init__(self):
        if any(v < 1 for v in (self.total_steps, self.batch_size, self.utd_ratio,
                              self.warmup_windows, self.updates_per_step, self.checkpoint_interval)):
            raise ValueError("training counts must be positive")


class Learner:
    """Backend owns update/save; foreground owns sample. Snapshot values are immutable."""

    def __init__(self, backend, replay, config: TrainingConfig, output):
        self.backend, self.replay, self.config = backend, replay, config
        self.output = Path(output)
        self._condition = threading.Condition()
        self._snapshot = backend.initial_snapshot
        self._version, self._budget = 0, 0
        self._stop = False
        self._error = None
        self._thread = threading.Thread(target=self._run, name="expo-learner", daemon=True)
        self._thread.start()

    def _check(self):
        if self._error is not None:
            raise RuntimeError("asynchronous learner failed; rollout stopped") from self._error

    def snapshot(self):
        with self._condition:
            self._check()
            return self._version, self._snapshot

    def add(self, episode):
        with self._condition:
            self._check()
            self.replay.add(episode)
            self._budget += len(episode.transitions) * self.config.updates_per_step
            self._condition.notify_all()

    def _ready(self):
        return (self._budget > 0 and self.replay.count() >= self.config.warmup_windows
                and (not self.config.success_only or self.replay.count(success_only=True) > 0))

    def _run(self):
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._stop or self._ready())
                    # A short one-episode run should still learn once if it
                    # supplied a complete eligible batch before shutdown.
                    if self._stop and (self._version > 0 or not self._ready()):
                        break
                    batch = self.replay.sample(self.config.batch_size * self.config.utd_ratio)
                    actor_batch = (self.replay.sample(self.config.batch_size, success_only=True)
                                   if self.config.success_only else None)
                    self._budget -= 1
                snapshot, metrics = self.backend.update(batch, actor_batch)
                with self._condition:
                    self._version += 1
                    self._snapshot = snapshot
                    version = self._version
                    self._condition.notify_all()
                append_metrics(self.output / "updates.jsonl", "update", version=version, **metrics)
                if version % self.config.checkpoint_interval == 0:
                    self.backend.save(version)
            self.backend.save(self._version)
        except BaseException as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        # A running JAX update cannot be safely interrupted. The caller stops the robot first.
        self._thread.join()
        self._check()


def train(client, backend, replay, config: TrainingConfig, output, *, prepare_episode):
    """prepare_episode runs while stopped, before reset; it owns task/scene reset policy."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    learner = Learner(backend, replay, config, output)
    pending = []
    steps, chunk_id = 0, 0
    run_id = uuid.uuid4().hex[:12]
    episode_index = 0

    def archive():
        episode = Episode(pending[0].context.episode_id, tuple(pending))
        save_episode(output / "episodes", episode)
        append_metrics(output / "rollouts.jsonl", "episode", episode_id=episode.episode_id,
                       env_steps=steps, length=len(pending), success=episode.success,
                       reason=pending[-1].verdict.reason)
        return episode

    try:
        while steps < config.total_steps:
            learner.snapshot()  # surface worker errors before any robot command
            client.stop()
            prepare_episode(episode_index)
            learner.snapshot()
            observation = client.start(f"{run_id}-{episode_index:06d}")
            pending = []
            while steps < config.total_steps:
                version, snapshot = learner.snapshot()
                actions, sample_info = backend.sample(observation, snapshot, only_base=version == 0)
                actions = np.asarray(actions)
                if actions.shape != (replay.horizon, 54) or not np.isfinite(actions).all():
                    raise ValueError("policy must return a finite [action_horizon,54] chunk")
                chunk_id += 1
                for index, action in enumerate(actions[:replay.replan_steps]):
                    learner.snapshot()
                    transition = client.step(action, policy_version=version, chunk_id=chunk_id, chunk_index=index)
                    steps += 1
                    if steps == config.total_steps and not transition.verdict.done:
                        transition = replace(transition, verdict=replace(transition.verdict, truncated=True,
                                                                          reason="training_step_limit"))
                    if index == 0:
                        transition = replace(transition, metadata={**transition.metadata, "sampling": sample_info})
                    pending.append(transition)
                    observation = transition.context.after
                    if transition.verdict.done:
                        client.stop()
                        break
                if pending[-1].verdict.done:
                    break
            episode = archive()
            pending = []
            learner.add(episode)
            episode_index += 1
    except BaseException as error:
        # Completed actions survive faults. Unknown outcomes of a failed remote step
        # are never fabricated as training transitions.
        try:
            client.stop()
        except BaseException as stop_error:
            error.add_note(f"robot stop also failed: {stop_error!r}")
        if isinstance(error, FeedbackError):
            pending.append(error.transition)
            steps += 1
        if pending:
            if not pending[-1].verdict.done:
                pending[-1] = replace(pending[-1], verdict=Verdict(truncated=True, reason="rollout_error"))
            try:
                archive()
            except BaseException as archive_error:
                error.add_note(f"partial episode archive failed: {archive_error!r}")
        raise
    finally:
        try:
            client.close()
        finally:
            try:
                learner.close()
            finally:
                backend.close()
    return steps

"""Learner budgets released at accepted episode boundaries."""

import json
from pathlib import Path


class EpisodeUpdateSchedule:
    def __init__(
        self,
        condition,
        transitions_per_update,
        *,
        episodes_per_batch=1,
        updates_per_batch=0,
    ):
        if (
            type(transitions_per_update) is not int
            or transitions_per_update < 0
            or type(episodes_per_batch) is not int
            or episodes_per_batch <= 0
            or type(updates_per_batch) is not int
            or updates_per_batch < 0
        ):
            raise ValueError(
                "update schedule requires valid nonnegative budgets and positive episode count"
            )
        if updates_per_batch:
            if transitions_per_update:
                raise ValueError(
                    "fixed batch updates cannot be combined with transitions_per_update"
                )
        elif not transitions_per_update or episodes_per_batch != 1:
            raise ValueError(
                "transition schedule requires positive K; episode batches require updates_per_batch"
            )
        self.condition = condition
        self.k = transitions_per_update
        self.episodes_per_batch, self.updates_per_batch = (
            episodes_per_batch,
            updates_per_batch,
        )
        self.accepted_episodes = 0
        self.collected = self.completed = self.pending = self.remainder = 0
        self.active = self.ready = self.closed = False

    def add_episode(self, steps, *, ready):
        if type(steps) is not int or steps <= 0:
            raise ValueError("accepted episode must contain positive steps")
        with self.condition:
            if self.active:
                raise RuntimeError(
                    "finish the previous update budget before collecting"
                )
            self.collected += steps
            self.accepted_episodes += 1
            if self.updates_per_batch:
                earned = (
                    self.updates_per_batch
                    if self.accepted_episodes % self.episodes_per_batch == 0
                    else 0
                )
            else:
                earned, self.remainder = divmod(self.remainder + steps, self.k)
            self.pending += earned
            self.ready = ready
            self.condition.notify_all()
            return earned

    def runnable(self):
        return self.ready and self.pending > 0 and not self.closed

    def begin(self):
        with self.condition:
            if self.active or not self.runnable():
                raise RuntimeError("no learner update credit available")
            self.pending -= 1
            self.active = True

    def finish(self):
        with self.condition:
            if not self.active:
                raise RuntimeError("no active learner update")
            self.completed += 1
            self.active = False
            self.condition.notify_all()

    def pause(self):
        self.set_ready(False)

    def set_ready(self, ready):
        with self.condition:
            self.ready = bool(ready)
            self.condition.notify_all()

    def wait(self, check_error):
        while True:
            check_error()
            with self.condition:
                if self.closed:
                    raise RuntimeError("learner schedule closed before budget finished")
                if not self.ready or (not self.pending and not self.active):
                    return
                self.condition.wait(timeout=0.05)

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            if self.active:
                raise RuntimeError("checkpoint requires a completed learner update")
            state = dict(
                version=1,
                k=self.k,
                collected=self.collected,
                completed=self.completed,
                pending=self.pending,
                remainder=self.remainder,
            )
            if self.updates_per_batch:
                state.update(
                    version=2,
                    mode="episode_batch",
                    episodes_per_batch=self.episodes_per_batch,
                    updates_per_batch=self.updates_per_batch,
                    accepted_episodes=self.accepted_episodes,
                    episodes_in_batch=self.accepted_episodes % self.episodes_per_batch,
                )
            return state

    def checkpoint_metadata(self):
        """Return the state stored in the same Orbax commit as the model."""
        return self.snapshot()

    def save(self, checkpoint):
        path = Path(checkpoint) / "update_schedule.json"
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(self.snapshot(), indent=2) + "\n")
        temp.replace(path)

    def restore(self, checkpoint, *, metadata=None):
        """Restore an atomic checkpoint state, with a legacy sidecar fallback.

        New checkpoints put this dictionary in Orbax ``custom_metadata``.  The
        sidecar remains readable so checkpoints made by the first K-schedule
        implementation can still be resumed when their model commit is valid.
        """
        if metadata is None:
            path = Path(checkpoint) / "update_schedule.json"
            if not path.exists():
                raise ValueError(
                    "checkpoint has no update schedule state; use a new run from SFT"
                )
            state = json.loads(path.read_text())
        else:
            state = metadata
        expected_version = 2 if self.updates_per_batch else 1
        if state.get("version") != expected_version or state.get("k") != self.k:
            raise ValueError("checkpoint update schedule does not match this run")
        values = [
            state[name] for name in ("collected", "completed", "pending", "remainder")
        ]
        valid = not any(type(v) is not int or v < 0 for v in values)
        if self.updates_per_batch:
            episodes = state.get("accepted_episodes")
            if (
                state.get("mode") != "episode_batch"
                or state.get("episodes_per_batch") != self.episodes_per_batch
                or state.get("updates_per_batch") != self.updates_per_batch
            ):
                raise ValueError("checkpoint batch schedule does not match this run")
            valid = (
                valid
                and type(episodes) is int
                and episodes >= 0
                and state.get("episodes_in_batch") == episodes % self.episodes_per_batch
                and state["remainder"] == 0
                and state["collected"] >= episodes
                and (episodes != 0 or state["collected"] == 0)
                and state["completed"] + state["pending"]
                == episodes // self.episodes_per_batch * self.updates_per_batch
            )
        else:
            valid = (
                valid
                and state["remainder"] < self.k
                and state["collected"]
                == (state["completed"] + state["pending"]) * self.k + state["remainder"]
            )
        if not valid:
            raise ValueError("inconsistent checkpoint update credits")
        self.collected, self.completed, self.pending, self.remainder = values
        if self.updates_per_batch:
            self.accepted_episodes = episodes

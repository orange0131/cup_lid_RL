"""Episode replay. A window always retains its original action-coordinate origin."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .types import Episode, Observation


@dataclass(frozen=True)
class Window:
    observation: Observation
    actions: np.ndarray
    next_observation: Observation
    reward: float
    mask: float
    done: bool


class Replay:
    """Caller synchronizes access; sampled windows own references to immutable episodes."""

    def __init__(self, capacity: int, replan_steps: int, horizon: int, discount: float, seed=0):
        if not 1 <= replan_steps <= horizon <= capacity or not 0 <= discount <= 1:
            raise ValueError("require 1 <= replan_steps <= horizon <= capacity and discount in [0,1]")
        self.capacity, self.replan_steps, self.horizon, self.discount = capacity, replan_steps, horizon, discount
        self._episodes = deque()
        self._size = 0
        self._rng = np.random.default_rng(seed)
        self._windows, self._success = [], []

    def add(self, episode: Episode):
        ts = episode.transitions
        if not ts or not ts[-1].verdict.done or any(t.verdict.done for t in ts[:-1]):
            raise ValueError("replay accepts completed episodes with exactly one final boundary")
        if len(ts) > self.capacity:
            raise ValueError("one episode exceeds replay capacity")
        for i, t in enumerate(ts):
            if t.context.episode_id != episode.episode_id or t.context.step != i:
                raise ValueError("episode transitions must be contiguous and ordered")
        self._episodes.append(episode)
        self._size += len(ts)
        while self._size > self.capacity:
            self._size -= len(self._episodes.popleft().transitions)
        self._windows, self._success = [], []
        for ep in self._episodes:
            for start in range(len(ep.transitions) - self.replan_steps + 1):
                end = ep.transitions[start + self.replan_steps - 1]
                # A timeout/abort has no reliable terminal value target.
                if end.verdict.truncated:
                    continue
                entry = (ep, start)
                self._windows.append(entry)
                if ep.success:
                    self._success.append(entry)

    def count(self, *, success_only=False):
        return len(self._success if success_only else self._windows)

    def sample(self, size: int, *, success_only=False):
        pool = self._success if success_only else self._windows
        if not pool or size < 1:
            raise ValueError("cannot sample an empty replay or a nonpositive batch")
        result = []
        for index in self._rng.integers(len(pool), size=size):
            ep, start = pool[index]
            end = start + self.replan_steps
            ts = ep.transitions
            actions = np.stack([ts[min(i, len(ts) - 1)].context.action
                                for i in range(start, start + self.horizon)])
            reward = sum(self.discount ** i * t.verdict.reward for i, t in enumerate(ts[start:end]))
            last = ts[end - 1]
            result.append(Window(ts[start].context.before, actions, last.context.after,
                                 reward, float(not last.verdict.terminated), last.verdict.done))
        return result

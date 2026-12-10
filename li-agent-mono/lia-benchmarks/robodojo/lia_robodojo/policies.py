"""Small deterministic policies for integration validation, with no model system."""

import numpy as np
from inspect_robots import Action, ActionChunk, PolicyConfig, PolicyInfo

from lia_robodojo.contracts import joint_vector


class HoldPolicy:
    config = PolicyConfig()

    def __init__(self, info, *, chunk_size=1):
        self.info = PolicyInfo(
            "robodojo_hold", info.action_space, info.observation_space
        )
        self.chunk_size = chunk_size
        self._target = None
        self._hz = info.control_hz

    def reset(self, scene, *, seed=None):
        self._target = None

    def act(self, observation):
        if self._target is None:
            self._target = joint_vector(observation.state)
        return ActionChunk(
            tuple(Action(self._target.copy()) for _ in range(self.chunk_size)),
            control_hz=self._hz,
        )


class TracePolicy(HoldPolicy):
    def __init__(self, info, actions):
        super().__init__(info)
        self.actions = np.asarray(actions, dtype=np.float64)
        self.index = 0

    def reset(self, scene, *, seed=None):
        self.index = 0

    def act(self, observation):
        action = self.actions[min(self.index, len(self.actions) - 1)].copy()
        self.index += 1
        return ActionChunk((Action(action),), control_hz=self._hz)

import time
import uuid
from dataclasses import replace

import numpy as np
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.types import Action, ActionChunk


class RgbdWamPolicy:
    def __init__(
        self,
        info,
        *,
        client,
        replan_steps=32,
        on_inference=None,
        prepare_observation=None,
        check=None,
    ):
        if info.action_space.shape != (16,) or info.control_hz != 30:
            raise ValueError("RGBD-WAM requires the 16D binary Wuji contract at 30 Hz")
        if type(replan_steps) is not int or not 1 <= replan_steps <= 32:
            raise ValueError("replan_steps must be in [1,32]")
        self.info = PolicyInfo(
            "rgbdwam_wuji_duet", info.action_space, info.observation_space
        )
        self.config = PolicyConfig(action_horizon=1, replan_interval=1)
        self.client, self.replan_steps = client, replan_steps
        self._on_inference = on_inference
        self._prepare_observation, self._check = prepare_observation, check
        self._actions, self._index = None, 0
        self._step = 0

    def reset(self, scene):
        self.client.reset()
        self._actions, self._index = None, 0
        self._step = 0

    def act(self, observation):
        if self._check:
            self._check()
        sample = (
            self._prepare_observation(observation)
            if self._prepare_observation
            else observation
        )
        sample = replace(sample, extra={**sample.extra, "frame_index": self._step})
        self.client.update(sample)
        self._step += 1
        elapsed = 0.0
        if self._actions is None or self._index == self.replan_steps:
            self._inference_id = uuid.uuid4().hex
            receipt = {
                "inference_id": self._inference_id,
                "frame_index": sample.extra["frame_index"],
                "state_time_s": sample.state_time,
                "selected_steps": self.replan_steps,
                "image_time_s": sample.image_times.get("head"),
                "source_samples": sample.extra.get("sensors", {}),
            }
            if self._on_inference:
                self._on_inference({**receipt, "status": "started"})
            started = time.monotonic()
            try:
                actions = np.asarray(self.client.predict())
                if actions.shape != (32, 16) or not np.isfinite(actions).all():
                    raise ValueError("model must produce finite [32,16] actions")
                if not np.isin(actions[:, [7, 15]], [0, 1]).all():
                    raise ValueError("model hand channels must be binary")
                if self._check:
                    self._check()
            except Exception as error:
                if self._on_inference:
                    self._on_inference(
                        {**receipt, "status": "failed", "error": str(error)}
                    )
                raise
            elapsed = time.monotonic() - started
            self._actions, self._index = actions.copy(), 0
            if self._on_inference:
                self._on_inference(
                    {
                        **receipt,
                        "status": "succeeded",
                        "actions": actions,
                        "duration_s": elapsed,
                    }
                )
        action = Action(
            self._actions[self._index].copy(),
            meta={"inference_id": self._inference_id, "chunk_index": self._index},
        )
        self._index += 1
        if self._check:
            self._check()
        return ActionChunk([action], control_hz=30.0, inference_latency_s=elapsed)

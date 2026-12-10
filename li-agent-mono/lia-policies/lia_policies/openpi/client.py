"""OpenPI client Policy. Inference runs in the independently locked model server."""

from dataclasses import dataclass
import time
import uuid

import numpy as np
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.types import Action, ActionChunk


@dataclass(frozen=True)
class LiberoConfig:
    checkpoint_ref: str = "gs://openpi-assets/checkpoints/pi05_libero/"
    config_name: str = "pi05_libero"
    image_key: str = "agentview"
    wrist_image_key: str = "wrist"
    state_key: str = "libero_state"
    replan_steps: int = 5

    def __post_init__(self):
        if type(self.replan_steps) is not int or self.replan_steps < 1:
            raise ValueError("replan_steps must be a positive integer")
        if not self.checkpoint_ref or not self.config_name:
            raise ValueError("checkpoint identity required")


class LiberoPolicy:
    """Two RGB images + measured EEF/axis-angle/finger state -> model action chunk.

    Images must already follow the checkpoint's training camera convention.
    Action execution and success belong to the Embodiment and Task respectively.
    No scripted fallback is provided for failed or invalid model responses.
    """

    def __init__(self, info, *, client, config=None, on_inference=None):
        self.settings = config or LiberoConfig()
        if info.action_space.shape != (7,):
            raise ValueError(
                "LIBERO Policy requires seven normalized EEF-delta/gripper actions"
            )
        self.info = PolicyInfo(
            "openpi_pi05_libero", info.action_space, info.observation_space
        )
        self.config = PolicyConfig(
            action_horizon=self.settings.replan_steps,
            replan_interval=self.settings.replan_steps,
        )
        self.client, self._hz, self._on_inference = (
            client,
            info.control_hz,
            on_inference,
        )

    def reset(self, scene):
        self.client.reset()

    def act(self, observation):
        from openpi_client import image_tools

        state = np.asarray(observation.state[self.settings.state_key], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError(
                "LIBERO state must be measured XYZ + axis-angle + two signed finger coordinates"
            )
        if not np.isfinite(observation.state_time):
            raise ValueError("finite source state time required")
        images = []
        for key in (self.settings.image_key, self.settings.wrist_image_key):
            if key not in observation.image_times or not np.isfinite(
                observation.image_times[key]
            ):
                raise ValueError(f"{key} source sampling time required")
            image = np.asarray(observation.images[key])
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError(f"{key} must be actual uint8 RGB HWC")
            images.append(
                image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(image, 224, 224)
                )
            )
        request = {
            "observation/image": images[0],
            "observation/wrist_image": images[1],
            "observation/state": state,
            "prompt": observation.instruction,
        }
        if not request["prompt"]:
            raise ValueError("task language instruction required")
        inference_id = uuid.uuid4().hex
        started = time.monotonic_ns()
        receipt = {
            "inference_id": inference_id,
            "checkpoint_ref": self.settings.checkpoint_ref,
            "config_name": self.settings.config_name,
            "source_state_time_s": observation.state_time,
            "source_image_times_s": dict(observation.image_times),
            "input": request,
            "selected_steps": self.settings.replan_steps,
        }
        if self._on_inference is not None:
            self._on_inference({**receipt, "status": "started"})
        reply = None
        try:
            reply = self.client.infer(request)
            actions = np.asarray(reply["actions"], dtype=np.float32)
            if (
                actions.ndim != 2
                or actions.shape[1] != 7
                or len(actions) < self.settings.replan_steps
                or not np.isfinite(actions).all()
            ):
                raise ValueError("model must return a finite [horizon,7] action chunk")
        except Exception as error:
            if self._on_inference is not None:
                self._on_inference(
                    {
                        **receipt,
                        "status": "failed",
                        "output": reply,
                        "duration_s": (time.monotonic_ns() - started) / 1e9,
                        "error": {"type": type(error).__name__, "message": str(error)},
                    }
                )
            raise
        duration_s = (time.monotonic_ns() - started) / 1e9
        if self._on_inference is not None:
            self._on_inference(
                {
                    **receipt,
                    "status": "succeeded",
                    "output": reply,
                    "duration_s": duration_s,
                }
            )
        return ActionChunk(
            [
                Action(
                    row.copy(), meta={"inference_id": inference_id, "chunk_index": i}
                )
                for i, row in enumerate(actions[: self.settings.replan_steps])
            ],
            control_hz=self._hz,
            inference_latency_s=duration_s,
            meta={
                "inference_id": inference_id,
                "checkpoint_ref": self.settings.checkpoint_ref,
            },
        )

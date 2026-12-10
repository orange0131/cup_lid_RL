from collections.abc import Callable, Mapping
import time
from typing import Any
import uuid

import numpy as np
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.types import Action, ActionChunk

from .protocol import (
    MODEL_ACTION_DIM,
    MODEL_ACTION_HORIZON,
    MODEL_ACTION_ORDER,
    MODEL_ACTION_REPRESENTATION,
    MODEL_IMAGE_FIELDS,
    Pi05CarConfig,
    model_to_mono,
    mono_to_model,
)


def _validate_server_metadata(
    metadata: Mapping[str, Any], config: Pi05CarConfig
) -> None:
    if not isinstance(metadata, Mapping):
        raise ValueError("Pi05 server metadata must be a mapping")
    expected = {
        "config": config.config_name,
        "action_dim": MODEL_ACTION_DIM,
        "action_horizon": MODEL_ACTION_HORIZON,
        "source_hz": config.model_action_hz,
        "checkpoint": config.checkpoint_ref,
        "action_representation": MODEL_ACTION_REPRESENTATION,
    }
    mismatches = {
        key: {"expected": expected_value, "actual": metadata.get(key)}
        for key, expected_value in expected.items()
        if metadata.get(key) != expected_value
    }
    actual_order = metadata.get("action_order")
    if (
        not isinstance(actual_order, (list, tuple))
        or tuple(actual_order) != MODEL_ACTION_ORDER
    ):
        mismatches["action_order"] = {
            "expected": MODEL_ACTION_ORDER,
            "actual": actual_order,
        }
    for key in ("checkpoint_manifest_sha256", "normalization_sha256"):
        if metadata.get(key) != getattr(config, key):
            mismatches[key] = {
                "expected": getattr(config, key),
                "actual": metadata.get(key),
            }
    for key, expected_bool in (("hardware_output", False), ("warmed_up", True)):
        if metadata.get(key) is not expected_bool:
            mismatches[key] = {"expected": expected_bool, "actual": metadata.get(key)}
    if mismatches:
        raise ValueError(f"unexpected Pi05 inference contract: {mismatches}")


def _validate_embodiment(info: Any, config: Pi05CarConfig) -> tuple[str, ...]:
    action_space = getattr(info, "action_space", None)
    if getattr(action_space, "shape", None) != (MODEL_ACTION_DIM,):
        raise ValueError("Pi05 car Policy requires a 54-dimensional action space")
    semantics = getattr(action_space, "semantics", None)
    if getattr(semantics, "control_mode", None) != "joint_pos":
        raise ValueError("Pi05 car Policy requires absolute joint-position actions")
    labels = tuple(getattr(semantics, "dim_labels", ()) or ())
    mono_to_model(np.zeros(MODEL_ACTION_DIM), labels)

    observation_space = getattr(info, "observation_space", None)
    state_fields = {
        field.key: field
        for field in getattr(getattr(observation_space, "state", None), "fields", ())
    }
    state_field = state_fields.get(config.state_key)
    if state_field is None or getattr(state_field, "shape", None) != (
        MODEL_ACTION_DIM,
    ):
        raise ValueError(
            f"observation space must declare {config.state_key!r} with shape (54,)"
        )
    if getattr(state_field, "unit", None) != "rad":
        raise ValueError(f"{config.state_key!r} must be expressed in radians")

    cameras = {camera.name: camera for camera in observation_space.cameras}
    for key in config.image_keys:
        spec = cameras.get(key)
        if spec is None or spec.channels != 3 or spec.height <= 0 or spec.width <= 0:
            raise ValueError(f"camera {key!r} must declare a nonempty RGB image")
    return labels


class Pi05CarPolicy:
    """Three RGB frames plus measured 54D joints -> a named 50-step chunk.

    The class performs model-layout translation and exposes the caller's
    explicit replanning interval.  It neither connects to hardware nor owns
    device scheduling.
    """

    def __init__(
        self,
        info: Any,
        *,
        client: Any,
        config: Pi05CarConfig,
        on_inference: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.settings = config
        self._joint_names = _validate_embodiment(info, config)
        self._embodiment_control_hz = getattr(info, "control_hz", None)
        required_methods = ("get_server_metadata", "infer", "reset")
        missing_methods = tuple(
            name
            for name in required_methods
            if not callable(getattr(client, name, None))
        )
        if missing_methods:
            raise TypeError(f"client is missing callable methods: {missing_methods}")
        metadata = client.get_server_metadata()
        _validate_server_metadata(metadata, config)
        self.server_metadata = dict(metadata)
        self.info = PolicyInfo(
            "pi05_car",
            info.action_space,
            info.observation_space,
            control_hz=float(config.model_action_hz),
            checkpoint=config.checkpoint_ref,
        )
        self.config = PolicyConfig(
            action_horizon=MODEL_ACTION_HORIZON,
            replan_interval=config.replan_interval,
        )
        self.client = client
        self._on_inference = on_inference

    def reset(self, scene: Any) -> None:
        self.client.reset()

    def _request(self, observation: Any) -> dict[str, Any]:
        state = np.asarray(observation.state[self.settings.state_key], dtype=np.float32)
        if state.shape != (MODEL_ACTION_DIM,) or not np.isfinite(state).all():
            raise ValueError(
                f"{self.settings.state_key} must be a finite 54D measured joint vector"
            )
        if not np.isfinite(observation.state_time):
            raise ValueError("finite source state time required")

        request: dict[str, Any] = {
            "observation/state": mono_to_model(state, self._joint_names).astype(
                np.float32, copy=False
            ),
            "prompt": observation.instruction,
        }
        if not isinstance(request["prompt"], str) or not request["prompt"].strip():
            raise ValueError("task language instruction required")
        for camera_key, model_field in zip(
            self.settings.image_keys, MODEL_IMAGE_FIELDS, strict=True
        ):
            if camera_key not in observation.image_times or not np.isfinite(
                observation.image_times[camera_key]
            ):
                raise ValueError(f"{camera_key} source sampling time required")
            if camera_key not in observation.images:
                raise ValueError(f"{camera_key} image required")
            image = np.asarray(observation.images[camera_key])
            if (
                image.ndim != 3
                or image.shape[2] != 3
                or image.size == 0
                or image.dtype != np.uint8
            ):
                raise ValueError(f"{camera_key} must be a nonempty HWC uint8 RGB image")
            request[model_field] = image
        source_times = [
            observation.state_time,
            *(observation.image_times[key] for key in self.settings.image_keys),
        ]
        if max(source_times) - min(source_times) > self.settings.max_source_skew_s:
            raise ValueError(
                f"state and image source timestamps exceed {self.settings.max_source_skew_s}s skew"
            )
        return request

    def act(self, observation: Any) -> ActionChunk:
        request = self._request(observation)
        inference_id = uuid.uuid4().hex
        started = time.monotonic_ns()
        receipt = {
            "inference_id": inference_id,
            "checkpoint_ref": self.settings.checkpoint_ref,
            "config_name": self.settings.config_name,
            "source_state_time_s": observation.state_time,
            "source_image_times_s": {
                key: observation.image_times[key] for key in self.settings.image_keys
            },
            "input": request,
            "model_horizon": MODEL_ACTION_HORIZON,
            "model_action_hz": self.settings.model_action_hz,
            "embodiment_control_hz": self._embodiment_control_hz,
            "replan_interval": self.settings.replan_interval,
            "max_source_skew_s": self.settings.max_source_skew_s,
            "server_metadata": self.server_metadata,
        }
        if self._on_inference is not None:
            self._on_inference({**receipt, "status": "started"})

        reply: Mapping[str, Any] | None = None
        try:
            reply = self.client.infer(request)
            if not isinstance(reply, Mapping) or "actions" not in reply:
                raise ValueError("model response must contain actions")
            model_actions = np.asarray(reply["actions"], dtype=np.float32)
            if model_actions.shape != (MODEL_ACTION_HORIZON, MODEL_ACTION_DIM):
                raise ValueError(
                    "model must return an action array with shape (50, 54)"
                )
            if not np.isfinite(model_actions).all():
                raise ValueError("model actions must be finite")
            actions = model_to_mono(model_actions, self._joint_names).astype(
                np.float32, copy=False
            )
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
                    row.copy(),
                    meta={"inference_id": inference_id, "chunk_index": index},
                )
                for index, row in enumerate(actions)
            ],
            control_hz=float(self.settings.model_action_hz),
            inference_latency_s=duration_s,
            meta={
                "inference_id": inference_id,
                "checkpoint_ref": self.settings.checkpoint_ref,
                "config_name": self.settings.config_name,
                "checkpoint_manifest_sha256": self.server_metadata[
                    "checkpoint_manifest_sha256"
                ],
                "normalization_sha256": self.server_metadata["normalization_sha256"],
                "action_representation": MODEL_ACTION_REPRESENTATION,
            },
        )


class Pi05WebsocketClient:
    def __init__(self, uri, *, timeout_s=300.0):
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        self._unpack = msgpack_numpy.unpackb
        self.timeout_s = timeout_s
        self.connection = connect(
            uri, compression=None, max_size=None, open_timeout=timeout_s
        )
        self.socket = self.connection.__enter__()
        try:
            self.metadata = msgpack_numpy.unpackb(self.socket.recv(timeout=timeout_s))
        except BaseException:
            self.connection.__exit__(None, None, None)
            raise
        self.packer = msgpack_numpy.Packer()

    def get_server_metadata(self):
        return dict(self.metadata)

    def infer(self, observation):
        self.socket.send(self.packer.pack(observation))
        reply = self.socket.recv(timeout=self.timeout_s)
        if isinstance(reply, str):
            raise RuntimeError(reply)
        return self._unpack(reply)

    def reset(self):
        pass

    def close(self):
        self.connection.__exit__(None, None, None)
        return {"resource": "pi05_client", "released": True}

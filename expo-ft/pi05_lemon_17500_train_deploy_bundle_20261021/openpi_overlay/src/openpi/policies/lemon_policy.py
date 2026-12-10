"""Data adapter for the dual-UR Lemon Pi0.5 task.

The dataset stores absolute joint targets.  This adapter only selects the
12 arm dimensions and maps the three camera streams; it does not convert
absolute targets to deltas.
"""

import dataclasses

import numpy as np

from openpi import transforms


STATE_DIM = 52
ACTION_DIM = 12
ARM_STATE_INDICES = tuple(range(6)) + tuple(range(26, 32))


def _image(value) -> np.ndarray:
    value = np.asarray(value)
    if np.issubdtype(value.dtype, np.floating):
        value = (255 * value).clip(0, 255).astype(np.uint8)
    if value.ndim == 3 and value.shape[0] == 3:
        value = value.transpose(1, 2, 0)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(f"Expected an RGB image, got {value.shape}")
    return value


@dataclasses.dataclass(frozen=True)
class LemonArmInputs(transforms.DataTransformFn):
    """Map repacked LeRobot samples to arm-only Pi0.5 inputs."""

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape[-1] == STATE_DIM:
            state = state[..., ARM_STATE_INDICES]
        elif state.shape[-1] != ACTION_DIM:
            raise ValueError(f"Expected 52-dim recorded state or 12-dim arm state, got {state.shape}")

        images = {
            "base_0_rgb": _image(data["observation/image"]),
            "left_wrist_0_rgb": _image(data["observation/left_wrist_image"]),
            "right_wrist_0_rgb": _image(data["observation/right_wrist_image"]),
        }
        result = {
            "state": state,
            "image": images,
            "image_mask": dict.fromkeys(images, np.True_),
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.shape[-1] != ACTION_DIM:
                raise ValueError(f"Expected 12-dim absolute arm targets, got {actions.shape}")
            result["actions"] = actions
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class LemonArmOutputs(transforms.DataTransformFn):
    """Return the first 12 model action dimensions for the two UR arms."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :ACTION_DIM]}


"""Data adapter for the dual-UR Lemon Pi0.5 task.

The dataset stores absolute joint targets.  This adapter only selects the
12 arm dimensions and maps the three camera streams; it does not convert
absolute targets to deltas.
"""

import dataclasses

import numpy as np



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
class LemonArmInputs:
    """Map repacked LeRobot samples to arm-only Pi0.5 inputs."""

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape[-1] == STATE_DIM:
            state = state[..., ARM_STATE_INDICES]
        elif state.shape[-1] != ACTION_DIM:
            raise ValueError(f"Expected 52-dim recorded state or 12-dim arm state, got {state.shape}")

        if not np.isfinite(state).all():
            raise ValueError("State contains NaN/Inf")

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
            if not np.isfinite(actions).all():
                raise ValueError("Actions contain NaN/Inf")
            result["actions"] = actions
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class LemonArmOutputs:
    """Return the first 12 model action dimensions for the two UR arms."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :ACTION_DIM]}



@dataclasses.dataclass(frozen=True)
class LemonRepack:
    """Accept LeRobot dotted keys or the canonical online slash keys."""

    def __call__(self, data: dict) -> dict:
        pairs = {
            "observation/state": "observation.state",
            "observation/image": "observation.images.cam0",
            "observation/left_wrist_image": "observation.images.cam1",
            "observation/right_wrist_image": "observation.images.cam2",
        }
        result = {dst: data[dst] if dst in data else data[src] for dst, src in pairs.items()}
        if "actions" in data or "action" in data:
            result["actions"] = data["actions"] if "actions" in data else data["action"]
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result

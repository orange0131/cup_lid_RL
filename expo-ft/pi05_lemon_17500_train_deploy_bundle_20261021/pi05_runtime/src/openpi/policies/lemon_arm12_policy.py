"""Three-camera dual-UR policy with arm-only state and absolute joint targets."""

import dataclasses

import numpy as np

from openpi import transforms


def _image(value) -> np.ndarray:
    value = np.asarray(value)
    if np.issubdtype(value.dtype, np.floating):
        value = (255 * value).astype(np.uint8)
    if value.ndim == 3 and value.shape[0] == 3:
        value = value.transpose(1, 2, 0)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(f"Expected RGB image, got {value.shape}")
    return value


@dataclasses.dataclass(frozen=True)
class LemonArmInputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape[-1] == 52:
            state = np.concatenate([state[..., :6], state[..., 26:32]], axis=-1)
        elif state.shape[-1] != 12:
            raise ValueError(f"Expected 52-dim recorded state or 12-dim arm state, got {state.shape}")
        images = {
            "base_0_rgb": _image(data["observation/image"]),
            "left_wrist_0_rgb": _image(data["observation/left_wrist_image"]),
            "right_wrist_0_rgb": _image(data["observation/right_wrist_image"]),
        }
        result = {"state": state, "image": images, "image_mask": dict.fromkeys(images, np.True_)}
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.shape[-1] != 12:
                raise ValueError(f"Expected 12-dim absolute arm targets, got {actions.shape}")
            result["actions"] = actions
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class LemonArmOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :12]}

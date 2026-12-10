"""Robot-specific transforms, without a dependency on the GPU stack."""
import numpy as np

from .types import IMAGE_FIELDS

MODEL_CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
ARM_MASK = np.array([True] * 7 + [False] * 20 + [True] * 7 + [False] * 20)


class FrankaInputs:
    def __call__(self, data):
        state = np.asarray(data["observation/state"], dtype=np.float32).copy()
        actions = np.asarray(data["actions"], dtype=np.float32).copy()
        if state.shape != (54,) or actions.shape[-1] != 54:
            raise ValueError("Franka transform expects 54D model-order state and actions")
        actions[..., ARM_MASK] -= state[ARM_MASK]
        return {
            "state": state, "actions": actions, "prompt": data["prompt"],
            "image": {k: data[f] for k, f in zip(MODEL_CAMERAS, IMAGE_FIELDS, strict=True)},
            "image_mask": {k: np.True_ for k in MODEL_CAMERAS},
        }


class FrankaOutputs:
    def __call__(self, data):
        actions = np.asarray(data["actions"])[..., :54].copy()
        actions[..., ARM_MASK] += np.asarray(data["state"])[..., :54][ARM_MASK]
        return {"actions": actions}


def transform_window(window, transform):
    """Transform all future absolute targets against the one initial measured state."""
    raw = window.observation.model_input()
    raw["actions"] = window.actions.copy()
    current = transform(raw)
    raw_next = window.next_observation.model_input()
    raw_next["actions"] = np.repeat(window.next_observation.joints[None], len(window.actions), axis=0)
    future = transform(raw_next)
    result = {k: v for k, v in current.items() if k in {
        "image", "image_mask", "state", "actions", "tokenized_prompt", "tokenized_prompt_mask",
        "token_ar_mask", "token_loss_mask",
    } and v is not None}
    for key in ("image", "image_mask", "state"):
        result[f"next_{key}"] = future[key]
    # Pi05's discrete-state tokens differ at t and t+r. Upstream's next-action
    # helper reuses current tokens; runtime's learner adapter corrects that seam.
    for key in ("tokenized_prompt", "tokenized_prompt_mask", "token_ar_mask", "token_loss_mask"):
        if future.get(key) is not None:
            result[f"next_{key}"] = future[key]
    result.update(rewards=np.float32(window.reward), masks=np.float32(window.mask),
                  dones=np.float32(window.done), valids=np.float32(1))
    return result

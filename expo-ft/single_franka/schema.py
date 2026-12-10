import hashlib

import cv2
import numpy as np

JOINTS = tuple(f"left_fr3v2_joint{i}" for i in range(1, 8))
PROMPT = "Pick up the cup lid and place it on the cocktail glass."
CAMERAS = ("observation.images.cam_head", "observation.images.wrist_left")
FIELDS = ("observation/image", "observation/wrist_image")


def letterbox(image):
    image = np.asarray(image)
    if (
        image.ndim != 3
        or image.shape[-1] != 3
        or not image.size
        or image.dtype != np.uint8
    ):
        raise ValueError("nonempty HWC uint8 RGB required")
    h, w = image.shape[:2]
    ratio = max(h / 224, w / 224)
    nh, nw = max(1, round(h / ratio)), max(1, round(w / ratio))
    out = np.zeros((224, 224, 3), np.uint8)
    top, left = (224 - nh) // 2, (224 - nw) // 2
    out[top : top + nh, left : left + nw] = cv2.resize(
        image, (nw, nh), interpolation=cv2.INTER_AREA
    )
    return out


def vector(value):
    value = np.array(value, dtype=np.float32, copy=True)
    if not value.ndim or value.shape[-1] != 7 or not np.isfinite(value).all():
        raise ValueError("seven finite absolute joint coordinates required")
    return value


def observation(state, head, wrist):
    return {
        "observation/state": vector(state),
        "observation/image": letterbox(head),
        "observation/wrist_image": letterbox(wrist),
        "prompt": PROMPT,
    }


def contract(norm_sha256, *, mode="train"):
    return {
        "profile": "single_franka_cap_v21",
        "mode": mode,
        "physical_action_dim": 7,
        "model_action_dim": 32,
        "action_horizon": 50,
        "control_hz": 20.0,
        "joint_names": list(JOINTS),
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "normalization_sha256": norm_sha256,
    }

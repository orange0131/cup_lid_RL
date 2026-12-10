"""Shared native conversions used by the CPU peer and the official worker."""

from __future__ import annotations

import hashlib

import math
from typing import Any

import numpy as np


def image_digests(images: dict) -> dict:
    """Hash the exact RGB bytes before transport, independent of renderer noise."""
    return {
        name: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        for name, value in images.items()
    }


def check_image_integrity(result: dict) -> None:
    if result.get("image_sha256") != image_digests(result["observation"]["images"]):
        raise ValueError("native image transport integrity check failed")


ACTION_KEYS = (
    "left_arm_joint_state",
    "left_ee_joint_state",
    "right_arm_joint_state",
    "right_ee_joint_state",
)
STATE_SHAPES = dict(zip(ACTION_KEYS, ((6,), (1,), (6,), (1,))))
STATE_SHAPES.update(left_ee_pose=(7,), right_ee_pose=(7,))
STATE_SHAPES["joint_target_state"] = (14,)
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
ACTION_LABELS = tuple(
    [f"left_joint{i}" for i in range(1, 7)]
    + ["left_gripper"]
    + [f"right_joint{i}" for i in range(1, 7)]
    + ["right_gripper"]
)


def validate_bounds(low, high) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    if (
        lo.shape != (14,)
        or hi.shape != (14,)
        or not np.isfinite([lo, hi]).all()
        or np.any(lo >= hi)
        or not np.array_equal(lo[[6, 13]], [0, 0])
        or not np.array_equal(hi[[6, 13]], [1, 1])
    ):
        raise ValueError("dual X5 requires finite 14D native bounds and [0,1] grippers")
    return lo, hi


def native_action(data, low, high, mode: str = "joint") -> dict[str, np.ndarray]:
    if mode != "joint":
        raise ValueError(
            "only native joint mode is supported; EE absolute wxyz poses need a quaternion-aware approver"
        )
    array = np.asarray(data)
    if array.shape != (14,) or array.dtype.kind not in "fiu":
        raise ValueError(
            f"joint action must be a numeric (14,) vector; got {array.shape}"
        )
    array = array.astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError("joint action contains non-finite values")
    lo, hi = validate_bounds(low, high)
    bad = np.flatnonzero((array < lo) | (array > hi))
    if len(bad):
        raise ValueError(
            f"action outside native limits at dimensions {bad.tolist()}; no clipping is applied"
        )
    return dict(
        zip(
            ACTION_KEYS,
            (
                array[:6].copy(),
                array[6:7].copy(),
                array[7:13].copy(),
                array[13:14].copy(),
            ),
        )
    )


def joint_vector(state: dict) -> np.ndarray:
    return np.concatenate([np.asarray(state[k], dtype=np.float64) for k in ACTION_KEYS])


def native_observation(raw: dict, timestamp: float, provenance: dict) -> dict[str, Any]:
    """Whitelist policy fields; reward, success and simulator truth never cross here."""
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("invalid simulator timestamp")
    images, state = {}, {}
    for name in CAMERAS:
        value = np.asarray(raw["vision"][name]["color"])
        if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3:
            raise ValueError(f"{name} must provide RGB uint8 HWC")
        images[name] = np.ascontiguousarray(value)
    for name, shape in STATE_SHAPES.items():
        if name == "joint_target_state":
            continue
        value = np.asarray(raw["state"][name], dtype=np.float64)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"invalid native state field {name}")
        state[name] = value.copy()
    state["joint_target_state"] = joint_vector(state)
    instruction = raw.get("instruction")
    if not isinstance(instruction, str) or not instruction:
        raise ValueError("native instruction must be a non-empty string")
    return {
        "images": images,
        "state": state,
        "instruction": instruction,
        "image_times": {name: timestamp for name in images},
        "state_time": timestamp,
        "extra": {"clock": "robodojo_sim", "state_sources": provenance},
    }


def native_outcome(
    *,
    done: bool,
    success: bool,
    action_count: int,
    step_limit: int,
    score_percent: float | None,
    reward: float | None,
    unstable: bool = False,
) -> dict:
    if unstable:
        raise RuntimeError("unstable_layout: excluded from policy results")
    if reward is not None and not math.isfinite(reward):
        raise ValueError("non-finite native reward")
    # Native `success` starts True, so it has meaning only after termination.
    won = bool(done and success)
    truncated = bool(done and not won and action_count >= step_limit)
    score = 1.0 if won else (score_percent / 100 if score_percent is not None else 0.0)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("native score must be 0..100 before normalization")
    return {
        "terminated": bool(done and not truncated),
        "truncated": truncated,
        "termination_reason": "success"
        if won
        else ("native_step_limit" if truncated else ("task_failure" if done else None)),
        "reward": reward,
        "success": won,
        "score": score,
        "policy_actions": action_count,
        "native_step_limit": step_limit,
        "complete": bool(done),
    }

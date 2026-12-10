from dataclasses import dataclass, field
from typing import Any

import numpy as np


CAMERAS = ("base", "left_wrist", "right_wrist")
IMAGE_FIELDS = ("observation/image", "observation/left_wrist_image", "observation/right_wrist_image")
HAND_JOINTS = (
    "thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip",
    "index_finger_mcp_flex", "index_finger_mcp_abd", "index_finger_pip", "index_finger_dip",
    "middle_finger_mcp_flex", "middle_finger_mcp_abd", "middle_finger_pip", "middle_finger_dip",
    "ring_finger_mcp_flex", "ring_finger_mcp_abd", "ring_finger_pip", "ring_finger_dip",
    "pinky_mcp_flex", "pinky_mcp_abd", "pinky_pip", "pinky_dip",
)
MODEL_JOINTS = tuple(
    name for side, prefix in (("left", "l"), ("right", "r"))
    for name in (
        *(f"{side}_fr3v2_joint{i}" for i in range(1, 8)),
        *(f"{prefix}_{joint}" for joint in HAND_JOINTS),
    )
)


@dataclass(frozen=True)
class Observation:
    joints: np.ndarray
    images: dict[str, np.ndarray]
    state_time: float
    image_times: dict[str, float]
    instruction: str
    clock_id: str = ""

    def model_input(self) -> dict[str, Any]:
        return {
            "observation/state": self.joints.copy(),
            "prompt": self.instruction,
            **{field: self.images[key] for key, field in zip(CAMERAS, IMAGE_FIELDS, strict=True)},
        }


@dataclass(frozen=True)
class Verdict:
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    success: bool = False
    reason: str = ""

    def __post_init__(self):
        if not np.isfinite(self.reward):
            raise ValueError("reward must be finite")
        if any(type(v) is not bool for v in (self.terminated, self.truncated, self.success)):
            raise ValueError("verdict flags must be booleans")
        if self.terminated and self.truncated:
            raise ValueError("a verdict cannot be both terminated and truncated")
        if self.success and not self.terminated:
            raise ValueError("success must terminate the episode")

    @property
    def done(self):
        return self.terminated or self.truncated


@dataclass(frozen=True)
class RewardContext:
    episode_id: str
    step: int
    before: Observation
    action: np.ndarray
    after: Observation


@dataclass(frozen=True)
class Transition:
    context: RewardContext
    proposed_action: np.ndarray
    verdict: Verdict
    policy_version: int = 0
    chunk_id: int = 0
    chunk_index: int = 0
    started_ns: int = 0
    finished_ns: int = 0
    is_hil: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Episode:
    episode_id: str
    transitions: tuple[Transition, ...]

    @property
    def success(self):
        return bool(self.transitions and self.transitions[-1].verdict.success)

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

import numpy as np


HAND_JOINT_SUFFIXES = (
    "thumb_cmc_flex",
    "thumb_cmc_abd",
    "thumb_mcp",
    "thumb_ip",
    "index_finger_mcp_flex",
    "index_finger_mcp_abd",
    "index_finger_pip",
    "index_finger_dip",
    "middle_finger_mcp_flex",
    "middle_finger_mcp_abd",
    "middle_finger_pip",
    "middle_finger_dip",
    "ring_finger_mcp_flex",
    "ring_finger_mcp_abd",
    "ring_finger_pip",
    "ring_finger_dip",
    "pinky_mcp_flex",
    "pinky_mcp_abd",
    "pinky_pip",
    "pinky_dip",
)

LEFT_ARM_JOINTS = tuple(f"left_fr3v2_joint{index}" for index in range(1, 8))
RIGHT_ARM_JOINTS = tuple(f"right_fr3v2_joint{index}" for index in range(1, 8))
LEFT_HAND_JOINTS = tuple(f"l_{name}" for name in HAND_JOINT_SUFFIXES)
RIGHT_HAND_JOINTS = tuple(f"r_{name}" for name in HAND_JOINT_SUFFIXES)
PI05_LEFT_ARM_JOINTS = tuple(f"left_fr3_joint{index}" for index in range(1, 8))
PI05_RIGHT_ARM_JOINTS = tuple(f"right_fr3_joint{index}" for index in range(1, 8))

# Default observation/action layout; callers may declare a different permutation.
MONO_JOINT_NAMES = (
    LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS
)

# The migrated Pi05 checkpoint was trained with each hand adjacent to its arm.
MODEL_JOINT_NAMES = (
    PI05_LEFT_ARM_JOINTS + LEFT_HAND_JOINTS + PI05_RIGHT_ARM_JOINTS + RIGHT_HAND_JOINTS
)
MONO_TO_MODEL_JOINT_NAME = MappingProxyType(
    {
        **dict(zip(LEFT_ARM_JOINTS, PI05_LEFT_ARM_JOINTS, strict=True)),
        **dict(zip(RIGHT_ARM_JOINTS, PI05_RIGHT_ARM_JOINTS, strict=True)),
        **{name: name for name in (*LEFT_HAND_JOINTS, *RIGHT_HAND_JOINTS)},
    }
)
MODEL_ACTION_ORDER = ("left_arm_7", "left_hand_20", "right_arm_7", "right_hand_20")
MODEL_ACTION_DIM = 54
MODEL_ACTION_HORIZON = 50
MODEL_ACTION_REPRESENTATION = "absolute_joint_positions_after_arm_delta_transform"
MAX_SOURCE_SKEW_S = 0.08
MODEL_IMAGE_FIELDS = (
    "observation/image",
    "observation/left_wrist_image",
    "observation/right_wrist_image",
)


@dataclass(frozen=True)
class Pi05CarConfig:
    """Expected checkpoint identity, model timing and observation field mapping."""

    checkpoint_ref: str
    model_action_hz: float
    replan_interval: int
    checkpoint_manifest_sha256: str
    normalization_sha256: str
    config_name: str = "pi05_fr3_wuji"
    state_key: str = "joint_position"
    image_keys: tuple[str, str, str] = ("cam0", "cam1", "cam2")
    max_source_skew_s: float = MAX_SOURCE_SKEW_S

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint_ref, str) or not self.checkpoint_ref.strip():
            raise ValueError("checkpoint_ref must identify the model checkpoint")
        if not isinstance(self.config_name, str) or not self.config_name.strip():
            raise ValueError("config_name must identify the Pi05 model configuration")
        if not isinstance(self.state_key, str) or not self.state_key.strip():
            raise ValueError("state_key must be non-empty")
        if (
            isinstance(self.model_action_hz, bool)
            or not isinstance(self.model_action_hz, (int, float))
            or not math.isfinite(self.model_action_hz)
            or self.model_action_hz <= 0
        ):
            raise ValueError("model_action_hz must be finite and positive")
        if (
            type(self.replan_interval) is not int
            or not 1 <= self.replan_interval <= MODEL_ACTION_HORIZON
        ):
            raise ValueError("replan_interval must be an integer between 1 and 50")
        if (
            isinstance(self.max_source_skew_s, bool)
            or not isinstance(self.max_source_skew_s, (int, float))
            or not math.isfinite(self.max_source_skew_s)
            or not 0 < self.max_source_skew_s <= MAX_SOURCE_SKEW_S
        ):
            raise ValueError("max_source_skew_s must be finite and in (0, 0.08]")
        for name in ("checkpoint_manifest_sha256", "normalization_sha256"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if len(self.image_keys) != 3 or any(
            not isinstance(key, str) or not key.strip() for key in self.image_keys
        ):
            raise ValueError(
                "image_keys must name base, left-wrist and right-wrist cameras"
            )
        if len(set(self.image_keys)) != 3:
            raise ValueError("image_keys must be distinct")


def _permutation(
    source_names: tuple[str, ...], target_names: tuple[str, ...]
) -> tuple[int, ...]:
    if len(source_names) != MODEL_ACTION_DIM or len(target_names) != MODEL_ACTION_DIM:
        raise ValueError("joint layout must contain exactly 54 names")
    if len(set(source_names)) != len(source_names):
        raise ValueError("source joint names must be unique")
    if len(set(target_names)) != len(target_names):
        raise ValueError("target joint names must be unique")
    source = set(source_names)
    target = set(target_names)
    if source != target:
        missing = sorted(target - source)
        unexpected = sorted(source - target)
        raise ValueError(
            f"joint layouts differ: missing={missing}, unexpected={unexpected}"
        )
    index = {name: position for position, name in enumerate(source_names)}
    return tuple(index[name] for name in target_names)


def _reorder(
    values: Any, source_names: tuple[str, ...], target_names: tuple[str, ...]
) -> np.ndarray:
    data = np.asarray(values)
    if data.ndim == 0 or data.shape[-1] != MODEL_ACTION_DIM:
        raise ValueError("joint values must have a final dimension of 54")
    return data[..., _permutation(tuple(source_names), tuple(target_names))]


def _mono_names_in_model_vocabulary(names: tuple[str, ...]) -> tuple[str, ...]:
    names = tuple(names)
    _permutation(names, MONO_JOINT_NAMES)
    return tuple(MONO_TO_MODEL_JOINT_NAME[name] for name in names)


def mono_to_model(
    values: Any, source_names: tuple[str, ...] = MONO_JOINT_NAMES
) -> np.ndarray:
    """Reorder one or more named mono vectors into the Pi05 model layout."""

    return _reorder(
        values, _mono_names_in_model_vocabulary(source_names), MODEL_JOINT_NAMES
    )


def model_to_mono(
    values: Any, target_names: tuple[str, ...] = MONO_JOINT_NAMES
) -> np.ndarray:
    """Reorder one or more Pi05 model vectors into the declared robot layout."""

    return _reorder(
        values, MODEL_JOINT_NAMES, _mono_names_in_model_vocabulary(target_names)
    )

"""The existing cap v2.1 checkpoint's measured-radian contract."""

from dataclasses import dataclass
import hashlib
import math

import numpy as np

JOINT_NAMES = tuple(f"left_fr3v2_joint{i}" for i in range(1, 8))
PROMPT = "Pick up the cup lid and place it on the cocktail glass."
ENVELOPE_MIN = np.array([-0.5316, -0.0782, -1.3564, -2.6798, -2.2709, 2.0874, 1.0938])
ENVELOPE_MAX = np.array([0.6248, 1.7287, -0.3362, -0.9333, -0.2917, 3.6071, 2.8423])


@dataclass(frozen=True)
class SingleFrankaConfig:
    checkpoint_ref: str
    config_name: str = "pi05_single_franka_cap_fullft_v1_20hz_b256"
    asset_id: str = "cup_insert_v1_20hz_300ep"
    prompt: str = PROMPT
    image_key: str = "cam0"
    wrist_image_key: str = "cam1"
    horizon: int = 50
    control_hz: float = 20.0
    speed_scale: float = 1.0
    execute_steps: int = 0
    drop_head: int = 2
    drop_head_max: int = 8
    min_keep_steps: int = 4
    refill_ratio: float = 0.6
    max_chunk_age_s: float = 1.0
    first_chunk_timeout_s: float = 30.0
    starvation_timeout_s: float = 2.0
    min_infer_interval_s: float = 0.25
    state_timeout_s: float = 0.3
    image_timeout_s: float = 0.5
    max_joint_step: float = 0.05
    max_velocity_correction_rad: float = 0.05
    handoff_blend_steps: int = 2
    track_error: float = 0.25
    track_hold_s: float = 0.5
    max_runtime_s: float = 120.0
    soft_margin: float = 0.15
    abort_deviation: float = 0.35
    lead_time_s: float = 0.02
    send_timeout_s: float = 3.0

    def __post_init__(self):
        if (
            not all(
                isinstance(v, str) and v.strip()
                for v in (
                    self.checkpoint_ref,
                    self.config_name,
                    self.asset_id,
                    self.prompt,
                    self.image_key,
                    self.wrist_image_key,
                )
            )
            or self.image_key == self.wrist_image_key
        ):
            raise ValueError(
                "checkpoint, task and two distinct camera identities required"
            )
        for name in (
            "horizon",
            "execute_steps",
            "drop_head",
            "drop_head_max",
            "min_keep_steps",
            "handoff_blend_steps",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not 1 <= self.min_keep_steps <= self.horizon <= 64:
            raise ValueError("min_keep_steps <= horizon <= 64 required")
        if not 1 <= self.handoff_blend_steps <= 6:
            raise ValueError("handoff_blend_steps must be in [1, 6]")
        if self.execute_steps > self.horizon or self.drop_head > self.drop_head_max:
            raise ValueError("invalid execution window or drop bounds")
        for name in (
            "control_hz",
            "speed_scale",
            "refill_ratio",
            "max_chunk_age_s",
            "first_chunk_timeout_s",
            "starvation_timeout_s",
            "min_infer_interval_s",
            "state_timeout_s",
            "image_timeout_s",
            "max_joint_step",
            "max_velocity_correction_rad",
            "track_error",
            "track_hold_s",
            "soft_margin",
            "abort_deviation",
            "max_runtime_s",
            "lead_time_s",
            "send_timeout_s",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.speed_scale > 1 or self.refill_ratio > 1:
            raise ValueError("speed_scale and refill_ratio cannot exceed 1")
        if self.control_hz != self.model_hz:
            raise ValueError(
                f"the model deployment control loop uses {self.model_hz:g} Hz"
            )

    @property
    def model_hz(self):
        return 20.0

    @property
    def joint_names(self):
        return JOINT_NAMES

    @property
    def envelope(self):
        return ENVELOPE_MIN, ENVELOPE_MAX

    def model_state(self, positions):
        return np.asarray(positions, dtype=np.float32)

    def validate_metadata(self, metadata):
        validate_metadata(metadata, self)


def validate_metadata(metadata, config):
    contract = metadata.get("contract") if isinstance(metadata, dict) else None
    if not isinstance(contract, dict):
        raise ValueError("missing single-Franka server contract")
    expected = {
        "contract_version": 2,
        "config": config.config_name,
        "checkpoint": config.checkpoint_ref,
        "asset_id": config.asset_id,
        "physical_action_dim": 7,
        "action_dim": 32,
        "action_horizon": config.horizon,
        "pi05": True,
        "discrete_state_input": True,
        "prompt_source": "dataset.meta/tasks.jsonl",
        "prompt_sha256": hashlib.sha256(config.prompt.encode()).hexdigest(),
    }
    mismatches = {
        key: (value, contract.get(key))
        for key, value in expected.items()
        if type(contract.get(key)) is not type(value) or contract.get(key) != value
    }
    if mismatches:
        raise ValueError(f"single-Franka server contract mismatch: {mismatches}")

"""Left-arm/Sharpa policy identity and model-space mapping."""

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .protocol import SingleFrankaConfig


def hand_preparation(config, action_space, current, actions):
    from .home import HomeConfig

    current = np.asarray(current, dtype=float)
    actions = np.asarray(actions, dtype=float)
    if (
        current.shape != action_space.shape
        or not np.isfinite(current).all()
        or actions.shape != (config.horizon, 29)
        or not np.isfinite(actions).all()
    ):
        raise ValueError(
            "hand preparation requires measured joints and a finite model chunk"
        )
    if np.any(actions < config.envelope[0] - config.abort_deviation) or np.any(
        actions > config.envelope[1] + config.abort_deviation
    ):
        raise ValueError("hand preparation model chunk exceeded the training envelope")
    names = config.joint_names[7:]
    labels = tuple(action_space.semantics.dim_labels)
    indices = [labels.index(name) for name in names]
    target = actions[0, 7:]
    limits = np.minimum(
        np.asarray(action_space.semantics.max_step, dtype=float)[indices]
        * config.control_hz,
        config.max_joint_step * config.control_hz,
    )
    if limits.shape != (22,) or not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError(
            "hand preparation requires finite positive device speed limits"
        )
    duration = max(
        1.0, float(np.max(np.pi * np.abs(target - current[indices]) / (2 * limits)))
    )
    duration = math.ceil(duration * config.control_hz) / config.control_hz
    motion = HomeConfig(
        tuple(target), duration_s=duration, hold_other_joints=True, joint_names=names
    )
    motion.body_target(action_space, current=current)
    return motion


@dataclass(frozen=True)
class SharpaConfig(SingleFrankaConfig):
    control_hz: float = 30.0

    @cached_property
    def plan(self):
        return json.loads(
            (Path(self.checkpoint_ref) / "deployment_identity.json").read_text()
        )["run_metadata"]["pi05-plan.json"]

    @property
    def model_hz(self):
        return 30.0

    @property
    def align_source_time(self):
        return True

    @cached_property
    def training_joints(self):
        return tuple(
            self.plan["config"]["runtime"]["task_spec"]["source_protocol"][
                "baseline_metadata"
            ]["fullft"]["joint_names"]
        )

    @property
    def joint_names(self):
        return tuple(
            n.replace("left_fr3_joint", "left_fr3v2_joint")
            for n in self.training_joints
        )

    @cached_property
    def norm(self):
        return json.loads(
            (
                Path(self.checkpoint_ref) / "assets" / self.asset_id / "norm_stats.json"
            ).read_text()
        )["norm_stats"]

    @property
    def envelope(self):
        return np.asarray(self.norm["state"]["q01"]), np.asarray(
            self.norm["state"]["q99"]
        )

    def __post_init__(self):
        super().__post_init__()
        values, vectors = self.plan["values"], self.plan["vectors"]
        facts = self.plan["config"]["dataset"]["inspection"]["facts"]
        if (
            self.plan["module"]
            != "company_tasks.pi05.cup_sharpa.baseline.cup_sharpa_fullft_v2"
            or (
                self.horizon,
                values["action_horizon"],
                values["rtc_max_delay"],
                vectors["fps"],
            )
            != (50, 50, 10, 30)
            or len(self.joint_names) != 29
            or len(set(self.joint_names)) != 29
            or self.config_name != self.plan["config_name"]
            or self.asset_id != values["asset_id"]
            or facts["prompts"] != [self.prompt]
            or vectors["state_indices"]["58"] != list(range(7)) + list(range(14, 36))
            or self.plan["config"]["runtime"]["task_spec"]["action_supervision"][
                "delta_mask"
            ]
            != [True] * 7 + [False] * 22
            or values["action_semantics"] != "delta"
        ):
            raise ValueError(
                "Sharpa policy differs from the checkpoint 29D / 30 Hz training contract"
            )
        low, high = self.envelope
        if (
            low.shape != (29,)
            or high.shape != (29,)
            or not np.isfinite([low, high]).all()
            or np.any(low > high)
        ):
            raise ValueError(
                "Sharpa normalization requires finite ordered 29D state bounds"
            )

    def model_state(self, positions):
        state = np.zeros(58, dtype=np.float32)
        state[list(range(7)) + list(range(14, 36))] = positions
        return state

    @property
    def service_contract(self):
        root = Path(self.checkpoint_ref)
        expected = dict(
            profile="left_fr3_sharpa_position_v2",
            checkpoint=str(root.resolve()),
            config=self.config_name,
            asset_id=self.asset_id,
            physical_action_dim=29,
            model_action_dim=32,
            raw_state_dim=58,
            action_horizon=50,
            action_hz=30,
            joint_names=list(self.training_joints),
            joint_unit="rad",
            state_indices=list(range(7)) + list(range(14, 36)),
            wire_action_semantics="absolute",
            arm_delta_dimensions=list(range(7)),
            default_prompt=self.prompt,
            checkpoint_identity_sha256=hashlib.sha256(
                (root / "deployment_identity.json").read_bytes()
            ).hexdigest(),
            normalization_sha256=hashlib.sha256(
                (root / "assets" / self.asset_id / "norm_stats.json").read_bytes()
            ).hexdigest(),
        )
        return expected

    def expo_contract(self, task_reward, *, episode_steps, assisted_steps):
        source = self.service_contract
        return dict(
            profile="single_franka_sharpa_rtc_v1",
            mode="train",
            physical_action_dim=29,
            raw_state_dim=58,
            model_action_dim=32,
            action_horizon=50,
            control_hz=30.0,
            joint_names=list(self.joint_names),
            prompt_sha256=hashlib.sha256(self.prompt.encode()).hexdigest(),
            normalization_sha256=source["normalization_sha256"],
            checkpoint_identity_sha256=source["checkpoint_identity_sha256"],
            training_action_semantics="arm_delta_hand_absolute",
            wire_action_semantics="absolute",
            arm_delta_dimensions=list(range(7)),
            state_indices=list(range(7)) + list(range(14, 36)),
            local_rtc_protocol=1,
            rtc_prefix_protocol=1,
            rtc_prefix_max_steps=10,
            edited_horizon=50,
            execution_steps=self.execute_steps,
            execution_mode="timed_trajectory",
            speed_scale=self.speed_scale,
            autonomous_episode_steps=episode_steps,
            assisted_episode_steps=assisted_steps,
            task_reward=task_reward,
        )

    def validate_metadata(self, metadata):
        expected = self.service_contract
        contract = metadata.get("contract", {})
        mismatches = {
            k: (v, contract.get(k)) for k, v in expected.items() if contract.get(k) != v
        }
        if mismatches:
            raise ValueError(f"Sharpa model service contract mismatch: {mismatches}")

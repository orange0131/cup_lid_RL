"""Checkpoint-bound Sharpa EXPO recipes and recorded shape initialization."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from .sharpa_model import read_contract, build_config


def get_config(name=None, *, assets_dir, asset_id=None, lora_finetune=True, **kwargs):
    from openpi.training import optimizer
    from .rtc_model import ExpoRTCConfig

    contract = read_contract(Path(assets_dir).parent)
    if asset_id is not None and asset_id != contract.asset_id:
        raise ValueError("Sharpa EXPO requires the checkpoint's own normalization")
    config = build_config(contract)
    model = ExpoRTCConfig(
        **{
            **dataclasses.asdict(config.model),
            "paligemma_variant": "gemma_2b_lora" if lora_finetune else "gemma_2b",
            "action_expert_variant": "gemma_300m_lora"
            if lora_finetune
            else "gemma_300m",
        }
    )
    values = json.loads((contract.checkpoint / "deployment_identity.json").read_text())[
        "run_metadata"
    ]["pi05-plan.json"]["values"]
    return dataclasses.replace(
        config,
        name=name or "pi05_sharpa_expo_lora",
        model=model,
        freeze_filter=model.get_freeze_filter(),
        lr_schedule=optimizer.CosineDecaySchedule(
            **{
                key: values[key]
                for key in ("warmup_steps", "peak_lr", "decay_steps", "decay_lr")
            }
        ),
        optimizer=optimizer.AdamW(
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=values["weight_decay"],
            clip_gradient_norm=values["clip_gradient_norm"],
        ),
    )


def control_contract(contract, task_reward):
    joints = [
        name.replace("left_fr3_joint", "left_fr3v2_joint")
        for name in contract.joint_names
    ]
    return dict(
        profile="single_franka_sharpa_rtc_v1",
        mode="train",
        physical_action_dim=29,
        raw_state_dim=58,
        model_action_dim=32,
        action_horizon=50,
        control_hz=30.0,
        joint_names=joints,
        prompt_sha256=hashlib.sha256(contract.prompt.encode()).hexdigest(),
        normalization_sha256=contract.norm_sha256,
        checkpoint_identity_sha256=contract.identity_sha256,
        training_action_semantics="arm_delta_hand_absolute",
        wire_action_semantics="absolute",
        arm_delta_dimensions=list(range(7)),
        state_indices=list(contract.state_indices),
        local_rtc_protocol=1,
        rtc_prefix_protocol=1,
        rtc_prefix_max_steps=10,
        edited_horizon=50,
        execution_steps=8,
        execution_mode="timed_trajectory",
        speed_scale=1.0,
        autonomous_episode_steps=3600,
        assisted_episode_steps=3600,
        task_reward=task_reward,
    )


def load(root, task, num_data=0):
    with np.load(root, allow_pickle=False) as data:
        if (
            str(data["checkpoint_identity_sha256"].item())
            != task.control_contract.checkpoint_identity_sha256
            or float(data["control_hz"]) != 30
            or str(data["prompt"].item()) != task.language_instruction
        ):
            raise ValueError("recorded Sharpa initialization identity mismatch")
        state = np.array(data["state"], np.float32)
        images = [np.array(data[key]) for key in ("image", "wrist_image")]
    if (
        state.shape != (58,)
        or not np.isfinite(state).all()
        or any(
            image.shape != (224, 224, 3) or image.dtype != np.uint8 for image in images
        )
    ):
        raise ValueError(
            "recorded Sharpa initialization requires 58D state and two RGB images"
        )
    sample = dict(
        zip(
            ("observation/state", "observation/image", "observation/wrist_image"),
            (state, *images),
        )
    )
    sample["prompt"] = task.language_instruction
    q = state[list(task.control_contract.state_indices)]
    rows = [
        dict(
            observations=sample,
            actions=q.copy(),
            rewards=0.0,
            masks=0.0,
            dones=True,
            is_hil=False,
            is_success=False,
        )
    ]
    if task.seed_replay:
        if not task.synthetic_validation:
            raise ValueError("recorded shape initialization must never seed RL replay")
        rows = [
            {
                **rows[0],
                "actions": q + np.float32(0.001 * np.sin(i / 10)),
                "rewards": float(i == task.validation_frames - 1),
                "masks": float(i < task.validation_frames - 1),
                "dones": i == task.validation_frames - 1,
                "is_success": True,
                "episode_success": True,
                "episode_human_assisted": False,
                "vla_eligible": True,
            }
            for i in range(task.validation_frames)
        ]
    return rows

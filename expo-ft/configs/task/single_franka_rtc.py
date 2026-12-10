import hashlib
import os
from pathlib import Path

import numpy as np
from ml_collections import ConfigDict

from single_franka.rtc_model import identity
from single_franka.schema import PROMPT, contract


def get_config():
    root = Path(os.environ["EXPO_SFT_CHECKPOINT"])
    values = identity(root)
    cfg = ConfigDict()
    cfg.env_type = "single_franka"
    cfg.env_name = "single_franka_cap"
    cfg.language_instruction = PROMPT
    cfg.control_hz = 20.0
    cfg.auto_reset_steps = 1200
    cfg.max_episode_steps = 1200
    cfg.example_action = np.zeros((1, 7), np.float64)
    cfg.edit_action_xyzg = False
    cfg.critic_camera_keys = ("base_0_rgb", "left_wrist_0_rgb")
    cfg.strict_rpc = True
    cfg.deferred_reward_protocol = 1
    cfg.milestone_rewards = dict(lift=0.1, at_cup=0.2, empty_grasp=-0.1, drop=-0.3)
    cfg.task_reward = dict(
        version="cap_jev_v3", minimum_probability=0.8,
        probability_weighted=False, event_rewards=cfg.milestone_rewards.to_dict(),
        terminal_rewards=dict(success=1.0, failure=-0.5, cup_toppled=-1.0),
    )
    cfg.motion_reward = dict(
        version="cap_motion_v1", control_hz=20.0, reference_seconds=20.0,
        velocity_soft_rad_s=0.6, velocity_full_rad_s=1.0,
        acceleration_soft_rad_s2=5.0, acceleration_full_rad_s2=20.0,
        velocity_weight=0.03, acceleration_weight=0.07,
    )
    cfg.dataset_loader = "single_franka.data:load"
    cfg.warmup_before_connect = True
    cfg.only_base_until_first_update = True
    cfg.synthetic_validation = os.environ.get("EXPO_SYNTHETIC_VALIDATION") == "1"
    cfg.seed_replay = cfg.synthetic_validation
    cfg.vla_expert = dict(
        enabled=not cfg.synthetic_validation, latest_episodes=50,
        expert_batch_size=16, online_success_batch_size=48,
    )
    cfg.validation_frames = 128
    cfg.local_rtc = True
    norm = root / "assets" / values["asset_id"] / "norm_stats.json"
    profile = contract(hashlib.sha256(norm.read_bytes()).hexdigest())
    profile.update(
        profile="single_franka_cap_rtc_v1",
        training_action_semantics="delta",
        wire_action_semantics="absolute",
        checkpoint_identity_sha256=hashlib.sha256(
            (root / "deployment_identity.json").read_bytes()
        ).hexdigest(),
        local_rtc_protocol=1,
        edited_horizon=50,
        execution_steps=8,
        execution_mode="timed_trajectory",
        speed_scale=1.0,
        autonomous_episode_steps=cfg.auto_reset_steps,
        assisted_episode_steps=cfg.max_episode_steps,
        task_reward=cfg.task_reward.to_dict(),
    )
    cfg.control_contract = profile
    return cfg

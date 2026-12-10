import hashlib
import os
from pathlib import Path

import numpy as np
from ml_collections import ConfigDict

from single_franka.schema import PROMPT, contract


def get_config():
    cfg = ConfigDict()
    cfg.env_type = "single_franka"
    cfg.env_name = "single_franka_cap"
    cfg.language_instruction = PROMPT
    cfg.control_hz = 20.0
    cfg.auto_reset_steps = 400
    cfg.example_action = np.zeros((1, 7), np.float64)
    cfg.edit_action_xyzg = False
    cfg.critic_camera_keys = ("base_0_rgb", "left_wrist_0_rgb")
    cfg.strict_rpc = True
    cfg.deferred_reward_protocol = 1
    cfg.milestone_rewards = dict(lift=0.1, at_cup=0.2)
    cfg.dataset_loader = "single_franka.data:load"
    cfg.warmup_before_connect = True
    cfg.only_base_until_first_update = True
    cfg.synthetic_validation = os.environ.get("EXPO_SYNTHETIC_VALIDATION") == "1"
    cfg.seed_replay = cfg.synthetic_validation
    cfg.validation_frames = 64
    norm = (
        Path(os.environ["EXPO_SFT_CHECKPOINT"])
        / "assets/cup_insert_v1_20hz_300ep/norm_stats.json"
    )
    cfg.control_contract = contract(hashlib.sha256(norm.read_bytes()).hexdigest())
    return cfg

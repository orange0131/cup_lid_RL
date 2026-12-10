import json
import os
from pathlib import Path

from ml_collections import ConfigDict
import numpy as np

from single_franka.sharpa_model import read_contract
from single_franka.sharpa_rl import control_contract


def get_config():
    contract = read_contract(os.environ["EXPO_SFT_CHECKPOINT"])
    rewards = Path(__file__).resolve().parents[1] / "reward"
    task_reward = json.loads((rewards / "two_lid_sharpa.task.json").read_text())
    cfg = ConfigDict(
        dict(
            env_type="single_franka",
            env_name="single_franka_cap",
            language_instruction=contract.prompt,
            control_hz=30.0,
            auto_reset_steps=3600,
            max_episode_steps=3600,
            example_action=np.zeros((1, 29), np.float64),
            edit_action_xyzg=False,
            critic_camera_keys=("base_0_rgb", "left_wrist_0_rgb"),
            strict_rpc=True,
            deferred_reward_protocol=1,
            task_reward=task_reward,
            milestone_rewards=task_reward["event_rewards"],
            motion_reward=json.loads(
                (rewards / "two_lid_sharpa.motion.json").read_text()
            ),
            dataset_loader="single_franka.sharpa_rl:load",
            warmup_before_connect=True,
            only_base_until_first_update=True,
            local_rtc=True,
            validation_frames=128,
            synthetic_validation=os.environ.get("EXPO_SYNTHETIC_VALIDATION") == "1",
            vla_expert=dict(
                enabled=os.environ.get("EXPO_SYNTHETIC_VALIDATION") != "1",
                latest_episodes=20,
                expert_batch_size=16,
                online_success_batch_size=48,
                dataset_roots=json.loads(os.environ["EXPO_EXPERT_DATASETS"])
                if "EXPO_EXPERT_DATASETS" in os.environ else [
                    "/mnt/data/train_platform/datasets/cup_sharpa/normal/cup_lids_left/A/1124_30_250_normal",
                    "/mnt/data/train_platform/datasets/cup_sharpa/normal/cup_lids_left/B/1124_26_251_normal",
                ],
            ),
        )
    )
    cfg.seed_replay = cfg.synthetic_validation
    cfg.control_contract = control_contract(contract, task_reward)
    return cfg

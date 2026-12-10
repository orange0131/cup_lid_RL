import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from openpi import transforms

from expo_ft.data.replay_buffer import PiReplayBuffer
from single_franka.sharpa_rl import get_config
from single_franka.sharpa_model import read_contract
from single_franka.rtc_rollout import collect_episode


CHECKPOINT = Path(
    os.environ.get("EXPO_SHARPA_CHECKPOINT", "/home/litchi/expo-ft/cup_franka_10000")
)


def test_sharpa_future_commands_use_each_original_arm_state_and_absolute_hand():
    config = get_config(assets_dir=str(CHECKPOINT / "assets"))
    buffer = PiReplayBuffer(np.zeros((1, 29), np.float32), 4, config, replan_steps=2)
    indices = list(read_contract(CHECKPOINT).state_indices)
    states = [np.arange(58, dtype=np.float32) * 0.01 + shift for shift in (0, 0.04)]
    commands = [state[indices] + 0.02 for state in states]
    for i, (state, command) in enumerate(zip(states, commands, strict=True)):
        buffer.insert(
            dict(
                observations={
                    "observation/state": state,
                    "observation/image": np.full((224, 224, 3), 127, np.uint8),
                    "observation/wrist_image": np.full((224, 224, 3), 127, np.uint8),
                    "prompt": read_contract(CHECKPOINT).prompt,
                },
                actions=command,
                rewards=float(i),
                masks=float(not i),
                dones=bool(i),
            )
        )
    inverse = transforms.Unnormalize(
        {"actions": buffer._data_config.norm_stats["actions"]},
        use_quantiles=buffer._data_config.use_quantile_norm,
    )
    for row in (0, 1):
        restored = inverse({"actions": buffer.dataset_dict["actions"][row]})["actions"][
            :, :29
        ]
        restored[:, :7] += states[row][:7]
        np.testing.assert_allclose(restored[0], commands[row], atol=2e-6)
        if row == 0:
            np.testing.assert_allclose(restored[1], commands[1], atol=2e-6)


def test_mixed_sharpa_episodes_keep_all_rl_data_but_only_autonomous_success_is_vla():
    config = get_config(assets_dir=str(CHECKPOINT / "assets"))
    buffer = PiReplayBuffer(np.zeros((1, 29), np.float32), 256, config, replan_steps=8)
    observation = {
        "observation/state": np.zeros(58, np.float32),
        "observation/image": np.full((224, 224, 3), 127, np.uint8),
        "observation/wrist_image": np.full((224, 224, 3), 127, np.uint8),
        "prompt": read_contract(CHECKPOINT).prompt,
    }
    for episode_index, (assisted, success) in enumerate(
        [(True, True), (False, True), (False, False)]
    ):
        rows = [
            dict(
                observations=observation,
                next_observations=observation,
                actions=np.full(29, 0.01, np.float32),
                source_time=1 + i / 30,
                rewards=float(success and i == 59),
                masks=float(i < 59),
                dones=i == 59,
                is_hil=assisted and i == 30,
                action_metadata=dict(
                    control_source="human" if assisted and i == 30 else "policy"
                ),
            )
            for i in range(60)
        ]

        def operation(name, fields):
            if name == "rtc_poll":
                return dict(episode_id="e", state="done", count=60)
            return dict(
                episode_id="e",
                offset=0,
                total=60,
                transitions=rows,
                success=success,
                human_assisted=assisted,
                reward_events=[],
            )

        result = collect_episode(
            SimpleNamespace(_call_operation=operation),
            "env",
            None,
            control_contract=dict(physical_action_dim=29, raw_state_dim=58),
        )
        for row in result["transitions"]:
            buffer.insert(row)
        if success:
            buffer.mark_episode_success(episode_index * 60, (episode_index + 1) * 60)
    assert len(buffer) == 180
    assert buffer.dataset_dict["is_hil"][30]
    assert (
        buffer.dataset_dict["rewards"][59] == buffer.dataset_dict["rewards"][119] == 1
    )
    assert buffer.dataset_dict["rewards"][179] == 0
    assert {10, 30, 90, 130}.issubset(buffer.sampleable_indices())
    assert not buffer.dataset_dict["vla_eligible"][:60].any()
    np.testing.assert_array_equal(
        buffer.sampleable_indices(vla_only=True), np.arange(60, 71)
    )
    buffer.restore_success_marks()
    np.testing.assert_array_equal(
        buffer.sampleable_indices(vla_only=True), np.arange(60, 71)
    )

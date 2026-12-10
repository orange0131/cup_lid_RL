import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from single_franka.rtc_rollout import (
    collect_episode,
    validate_episode,
    validate_event_order,
)
from single_franka.task_reward import bind_task_reward


CONTRACT = json.loads(
    (Path(__file__).parents[1] / "configs/reward/two_lid_sharpa.task.json").read_text()
)


def event(name, stamp, index=None):
    return dict(
        event_id=name,
        episode_seconds=stamp,
        transition_index=int(stamp * 30) if index is None else index,
    )


def test_larger_then_smaller_lid_progress_is_validated_on_server():
    validate_event_order(
        [
            event("large_lift", 2),
            event("large_seated", 15),
            event("small_lift", 30),
            event("small_seated", 80),
        ],
        task_reward=CONTRACT,
    )


@pytest.mark.parametrize(
    "events",
    [
        [event("small_lift", 2)],
        [event("large_lift", 2), event("large_seated", 15), event("small_lift", 10)],
        [event("large_lift", 2), event("large_drop", 2)],
        [event("large_lift", 2, index=100), event("large_drop", 3, index=50)],
    ],
)
def test_incomplete_or_reversed_order_never_enters_replay(events):
    with pytest.raises(ValueError, match="milestone order"):
        validate_event_order(events, task_reward=CONTRACT)


def test_reward_version_and_semantics_cannot_mix_with_old_replay(tmp_path):
    bind_task_reward(tmp_path, CONTRACT, resuming=False)
    bind_task_reward(tmp_path, CONTRACT, resuming=True)
    with pytest.raises(ValueError, match="new EXPO_RUN_NAME"):
        bind_task_reward(tmp_path, {**CONTRACT, "version": "cap_jev_v3"}, resuming=True)


def reviewed_episode(outcome, source="human_review"):
    reward = CONTRACT["terminal_rewards"][outcome]
    obs = {
        "observation/state": np.zeros(58),
        "observation/image": np.zeros((224, 224, 3), np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
    }
    return [
        dict(
            observations=obs,
            next_observations=obs,
            actions=np.zeros(29),
            source_time=1.0,
            rewards=reward,
            masks=0.0,
            dones=True,
            action_metadata=dict(
                reward_provenance=dict(
                    source=source,
                    label="success" if outcome == "success" else "failure",
                    terminal_outcome=outcome,
                    terminal_reward=reward,
                    reward_version=CONTRACT["version"],
                    reward_probability=1.0,
                )
            ),
        )
    ]


@pytest.mark.parametrize("outcome", ["success", "failure", "cup_toppled"])
def test_sharpa_server_requires_review_even_for_confident_visual_outcomes(outcome):
    rows = reviewed_episode(outcome)
    validate_episode(
        rows, outcome == "success", task_reward=CONTRACT, action_dim=29, state_dim=58
    )
    rows[-1]["action_metadata"]["reward_provenance"]["source"] = "jev"
    with pytest.raises(ValueError, match="requires human reward review"):
        validate_episode(
            rows,
            outcome == "success",
            task_reward=CONTRACT,
            action_dim=29,
            state_dim=58,
        )


def test_sharpa_upload_rejects_uncalibrated_dense_reward_events():
    def operation(name, fields):
        if name == "rtc_poll":
            return dict(episode_id="e", state="done", count=1)
        return dict(
            episode_id="e",
            offset=0,
            total=1,
            transitions=reviewed_episode("success"),
            success=True,
            reward_events=[event("large_lift", 0.5)],
        )

    with pytest.raises(ValueError, match="uncalibrated milestone"):
        collect_episode(
            SimpleNamespace(_call_operation=operation),
            "env",
            None,
            task_reward=CONTRACT,
            control_contract=dict(physical_action_dim=29, raw_state_dim=58),
        )

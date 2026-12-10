from copy import deepcopy
import json
from pathlib import Path

from ml_collections import ConfigDict
import numpy as np
import pytest

from single_franka.rtc_rollout import validate_episode, validate_event_order
from single_franka.task_reward import bind_task_reward


CONTRACT = dict(
    version="cap_jev_v3", minimum_probability=0.8, probability_weighted=False,
    event_rewards=dict(lift=0.1, at_cup=0.2, empty_grasp=-0.1, drop=-0.3),
    terminal_rewards=dict(success=1.0, failure=-0.5, cup_toppled=-1.0),
)


def episode(outcome, source="jev", probability=0.8):
    reward = CONTRACT["terminal_rewards"][outcome]
    success = outcome == "success"
    obs = {"observation/state": np.zeros(7),
           "observation/image": np.zeros((224, 224, 3), np.uint8),
           "observation/wrist_image": np.zeros((224, 224, 3), np.uint8)}
    provenance = dict(source=source, label="success" if success else "failure",
                      terminal_outcome=outcome, reward_version="cap_jev_v3",
                      terminal_reward=reward, reward_probability=probability)
    return [dict(observations=obs, next_observations=obs, actions=np.zeros(7),
                 source_time=1.0, rewards=reward, dones=True, masks=0.0,
                 action_metadata=dict(reward_provenance=provenance))], success


@pytest.mark.parametrize("outcome", ["success", "failure", "cup_toppled"])
@pytest.mark.parametrize("source", ["jev", "human_review"])
def test_fixed_positive_and_negative_outcomes_pass_complete_episode_validation(outcome, source):
    rows, success = episode(outcome, source)
    validate_episode(rows, success, task_reward=CONTRACT)
    rows[-1]["rewards"] += 0.1
    with pytest.raises(ValueError, match="terminal reward"):
        validate_episode(rows, success, task_reward=CONTRACT)


@pytest.mark.parametrize("field,value", [
    ("terminal_outcome", "unknown"), ("terminal_outcome", "success"),
    ("terminal_reward", 0.0), ("terminal_reward", -1.0),
    ("reward_version", "cap_jev_v2"), ("source", "unverified"),
    ("reward_probability", 0.79), ("reward_probability", float("nan")),
    ("reward_probability", True),
])
def test_mismatched_or_uncertain_terminal_provenance_is_rejected(field, value):
    rows, success = episode("failure")
    rows[-1]["action_metadata"]["reward_provenance"][field] = value
    with pytest.raises(ValueError):
        validate_episode(rows, success, task_reward=CONTRACT)


def test_task_reward_manifest_rejects_old_or_changed_replay_without_overwriting(tmp_path):
    with pytest.raises(ValueError, match="task reward differs"):
        bind_task_reward(tmp_path, CONTRACT, resuming=True)
    bind_task_reward(tmp_path, ConfigDict(CONTRACT), resuming=False)
    bind_task_reward(tmp_path, CONTRACT, resuming=True)
    for field, value in [("version", "cap_jev_v2"), ("minimum_probability", 0.7),
                         ("probability_weighted", True),
                         ("terminal_rewards", dict(success=1, failure=0, cup_toppled=-1))]:
        different = {**CONTRACT, field: value}
        with pytest.raises(ValueError, match="task reward differs"):
            bind_task_reward(tmp_path, different, resuming=True)
    assert json.loads((tmp_path / "task_reward.json").read_text()) == CONTRACT


def test_config_and_client_advertise_identical_reward_contract(monkeypatch):
    from configs.task.single_franka_rtc import get_config
    monkeypatch.setenv("EXPO_SFT_CHECKPOINT", str(Path(".deploy/checkpoints/pi05_single_RTC").resolve()))
    assert get_config().task_reward.to_dict() == CONTRACT


def test_legacy_weighted_terminal_rewards_remain_valid():
    settings = deepcopy(CONTRACT)
    settings.update(version="cap_jev_v2", minimum_probability=0.3, probability_weighted=True)
    settings.pop("terminal_rewards")
    rows, success = episode("success", probability=0.6)
    rows[-1]["rewards"] = 0.6
    rows[-1]["action_metadata"]["reward_provenance"].update(
        reward_version="cap_jev_v2", terminal_reward=0.6
    )
    validate_episode(rows, success, task_reward=settings)


@pytest.mark.parametrize("events", [
    [dict(event_id="drop", transition_index=2, episode_seconds=1)],
    [dict(event_id="lift", transition_index=2, episode_seconds=1),
     dict(event_id="drop", transition_index=1, episode_seconds=2)],
    [dict(event_id="lift", transition_index=1, episode_seconds=1),
     dict(event_id="drop", transition_index=2, episode_seconds=1)],
    [dict(event_id="lift", transition_index=1, episode_seconds=0)],
])
def test_drop_requires_earlier_lift_and_valid_source_times(events):
    with pytest.raises(ValueError):
        validate_event_order(events)


def test_distinct_events_may_map_to_same_control_transition():
    validate_event_order([dict(event_id="lift", transition_index=1, episode_seconds=1),
                          dict(event_id="drop", transition_index=1, episode_seconds=1.01)])

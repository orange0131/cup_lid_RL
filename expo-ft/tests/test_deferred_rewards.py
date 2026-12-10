from copy import deepcopy
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest

from expo_ft.env.env_client import EnvClient
from expo_ft.utils.loop_utils import EpisodeSink
from expo_ft.data.replay_buffer import PiReplayBuffer


def make_sink(terminal_reward=0.0):
    inserted = []
    sink = EpisodeSink(
        SimpleNamespace(insert_transition=lambda t: inserted.append(deepcopy(t))),
        Lock(),
        None,
        None,
        None,
        save_buffer=False,
        checkpoint_model=False,
        checkpoint_interval=0,
        start_step=0,
    )
    for i in range(4):
        sink.record_transition(
            100 + i,
            dict(
                rewards=terminal_reward if i == 3 else 0.0,
                masks=float(i != 3),
                dones=i == 3,
            ),
        )
    return sink, inserted


def events():
    return [
        dict(event_id="lift", transition_index=0, reward=0.1),
        dict(event_id="at_cup", transition_index=2, reward=0.2),
    ]


@pytest.mark.parametrize("terminal_reward,total", [(0, 0.3), (1, 1.3)])
def test_milestones_reach_replay_at_original_transitions(terminal_reward, total):
    sink, inserted = make_sink(terminal_reward)
    assert sink.apply_reward_events(
        events(), dict(lift=0.1, at_cup=0.2)
    ) == pytest.approx(0.3)
    sink.flush_transitions()
    assert [t["rewards"] for t in inserted] == [0.1, 0, 0.2, terminal_reward]
    assert sum(t["rewards"] for t in inserted) == pytest.approx(total)
    assert [t["dones"] for t in inserted] == [False, False, False, True]
    assert not any(t.get("is_success", False) for t in inserted)


@pytest.mark.parametrize(
    "bad",
    [
        dict(event_id="at_cup", transition_index=99, reward=0.2),
        dict(event_id="lift", transition_index=2, reward=0.1),
        dict(event_id="at_cup", transition_index=2, reward=1),
        dict(event_id="at_cup", transition_index=True, reward=0.2),
    ],
)
def test_invalid_batch_is_rejected_atomically(bad):
    sink, _ = make_sink()
    with pytest.raises(ValueError):
        sink.apply_reward_events([events()[0], bad], dict(lift=0.1, at_cup=0.2))
    assert all(t["rewards"] == 0 for _, t in sink._transitions)


def test_duplicate_delivery_rejected_but_new_episode_can_earn_again():
    sink, inserted = make_sink()
    sink.apply_reward_events(events(), dict(lift=0.1, at_cup=0.2))
    with pytest.raises(ValueError, match="duplicate"):
        sink.apply_reward_events(events(), dict(lift=0.1, at_cup=0.2))
    sink.flush_transitions()
    sink.record_transition(200, dict(rewards=1.0, masks=0.0, dones=True))
    sink.apply_reward_events([events()[0]], dict(lift=0.1, at_cup=0.2))
    sink.flush_transitions()
    assert inserted[-1]["rewards"] == pytest.approx(1.1)


def test_rpc_carries_events_separately_from_terminal_success(monkeypatch):
    client = EnvClient(strict_rpc=True)
    response = dict(
        observation={"state": "terminal"},
        done=True,
        success=False,
        reward=0.0,
        mask=0.0,
        reward_events=events(),
    )
    monkeypatch.setattr(client, "_call_operation", lambda *args: response)
    assert client.get_observation("episode") == response["observation"]
    assert client.get_info_for_step("episode") == (True, False, 0.0, 0.0)
    assert client.pop_reward_events() == events()
    assert client.pop_reward_events() == []


def test_protocol_negotiation_refuses_old_client(monkeypatch):
    client = EnvClient(strict_rpc=True)
    monkeypatch.setattr(
        client,
        "_call_operation",
        lambda *args: dict(env_id="old", task_description="old"),
    )
    with pytest.raises(RuntimeError, match="deferred reward"):
        client.create_env(dict(deferred_reward_protocol=1))


def label_buffer(size, **fields):
    buffer = PiReplayBuffer.__new__(PiReplayBuffer)
    buffer._size = buffer._capacity = size
    buffer._insert_index = 0
    buffer.dataset_dict = dict(is_hil=np.zeros(size, bool),
                              episode_human_assisted=np.full(size, -1, np.int8),
                              vla_eligible=np.zeros(size, bool), **fields)
    return buffer


def test_partial_rewards_never_restore_as_successful_actor_data():
    buffer = label_buffer(6,
        dones=np.array([False, False, True, False, False, True]),
        rewards=np.array([0.0, 0.0, 0.3, 0.1, 0.2, 1.0]),
        is_success=np.ones(6, bool),
    )
    buffer.restore_success_marks()
    assert buffer.dataset_dict["is_success"].tolist() == [
        False,
        False,
        False,
        True,
        True,
        True,
    ]


@pytest.mark.parametrize("success", [False, True])
def test_motion_penalties_and_milestones_keep_success_labels_after_restore(success):
    from dataclasses import asdict
    from single_franka.motion_reward import MotionReward, apply_motion_reward

    rows = [
        dict(
            actions=np.full(7, (i % 2) * 0.05),
            rewards=float(success and i == 3),
            dones=i == 3,
            masks=float(i != 3),
            is_hil=False,
            action_metadata=dict(
                control_source="policy",
                control_epoch=0,
                action_source="submitted_trajectory_reference",
                reference_at_monotonic_s=10 + i / 20,
            ),
        )
        for i in range(4)
    ]
    shaped, metrics = apply_motion_reward(rows, asdict(MotionReward()))
    sink, inserted = make_sink()
    sink._transitions.clear()
    for i, row in enumerate(shaped):
        sink.record_transition(i, row)
    sink.apply_reward_events(events(), dict(lift=0.1, at_cup=0.2))
    sink.flush_transitions()
    assert sum(row["rewards"] for row in inserted) == pytest.approx(
        float(success) + 0.3 - metrics["reward/motion_penalty"]
    )
    buffer = label_buffer(4,
        dones=np.array([row["dones"] for row in inserted]),
        rewards=np.array([row["rewards"] for row in inserted]),
        is_success=np.full(4, not success),
    )
    buffer.restore_success_marks()
    assert buffer.dataset_dict["is_success"].tolist() == [success] * 4


def test_weighted_positive_and_negative_events_reach_replay_once():
    sink, inserted = make_sink(terminal_reward=0.7)
    weighted = [dict(event_id=name, transition_index=i, base_reward=base,
                     probability=0.8, reward=base * 0.8)
                for i, (name, base) in enumerate((('empty_grasp', -0.1), ('lift', 0.1), ('at_cup', 0.2)))]
    allowed = dict(lift=0.1, at_cup=0.2, empty_grasp=-0.1)
    assert sink.apply_reward_events(weighted, allowed, minimum_probability=0.5) == pytest.approx(0.16)
    with pytest.raises(ValueError, match="duplicate"):
        sink.apply_reward_events(weighted, allowed, minimum_probability=0.5)
    sink.flush_transitions()
    assert [t['rewards'] for t in inserted] == pytest.approx([-0.08, 0.08, 0.16, 0.7])
    assert inserted[0]['action_metadata']['task_reward_events'][0]['event_id'] == 'empty_grasp'


@pytest.mark.parametrize('p,reward', [(0.5, -0.05), (1.1, -0.11), (float('nan'), -0.1), (0.8, -0.1), (True, -0.1)])
def test_weighted_event_rejects_wrong_amount_or_probability_atomically(p, reward):
    sink, _ = make_sink()
    event = dict(event_id='empty_grasp', transition_index=1, base_reward=-0.1, probability=p, reward=reward)
    with pytest.raises(ValueError):
        sink.apply_reward_events([event], dict(empty_grasp=-0.1), minimum_probability=0.5)
    assert all(t['rewards'] == 0 for _, t in sink._transitions)


@pytest.mark.parametrize('success,terminal_reward', [(True, 0.49), (False, 0.7)])
def test_explicit_success_is_independent_of_weighted_reward_after_restore(success, terminal_reward):
    buffer = label_buffer(3, dones=np.array([False, False, True]),
        rewards=np.array([0, -0.1, terminal_reward]), is_success=np.zeros(3, bool),
        episode_success=np.full(3, int(success), dtype=np.int8))
    buffer.restore_success_marks()
    assert buffer.dataset_dict['is_success'].tolist() == [success] * 3


def test_fixed_v3_rewards_reach_replay_once_with_negative_terminal_and_drop():
    sink, inserted = make_sink(terminal_reward=-0.5)
    allowed = dict(lift=0.1, at_cup=0.2, empty_grasp=-0.1, drop=-0.3)
    batch = [dict(event_id=name, transition_index=i, base_reward=base,
                  probability=0.8, reward=base)
             for i, (name, base) in enumerate(allowed.items())]
    assert sink.apply_reward_events(batch, allowed, minimum_probability=0.8,
                                    probability_weighted=False) == pytest.approx(-0.1)
    with pytest.raises(ValueError, match="duplicate"):
        sink.apply_reward_events(batch, allowed, minimum_probability=0.8, probability_weighted=False)
    sink.flush_transitions()
    assert sum(row["rewards"] for row in inserted) == pytest.approx(-0.6)


@pytest.mark.parametrize("changes", [dict(probability=0.79), dict(reward=-0.24),
                                     dict(base_reward=-0.2), dict(transition_index=99)])
def test_fixed_v3_events_reject_wrong_probability_amount_or_index_atomically(changes):
    sink, _ = make_sink(-0.5)
    batch = [dict(event_id="lift", transition_index=0, base_reward=0.1, probability=0.8, reward=0.1),
             dict(event_id="drop", transition_index=2, base_reward=-0.3, probability=0.8,
                  reward=-0.3)]
    batch[-1].update(changes)
    with pytest.raises(ValueError):
        sink.apply_reward_events(batch, dict(lift=0.1, drop=-0.3), minimum_probability=0.8,
                                 probability_weighted=False)
    assert [t["rewards"] for _, t in sink._transitions] == [0, 0, 0, -0.5]

import json
from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest

import expo_ft.agents  # noqa: F401
from expo_ft.data.replay_buffer import PiReplayBuffer
from single_franka.rtc_rollout import collect_episode
from single_franka.training_contract import bind_sampling_contract
from test_batch_update_contract import mixed_processor


def replay(length=120, *, write=0):
    buffer = PiReplayBuffer.__new__(PiReplayBuffer)
    buffer._size = buffer._capacity = length
    buffer._insert_index = write
    buffer._replan_steps, buffer._action_horizon = 8, 50
    chronology = (write + np.arange(length)) % length
    buffer.dataset_dict = dict(
        is_success=np.zeros(length, bool), episode_success=np.ones(length, np.int8),
        episode_human_assisted=np.zeros(length, np.int8), is_hil=np.zeros(length, bool),
        vla_eligible=np.ones(length, bool), dones=np.zeros(length, bool),
        rewards=np.zeros(length, np.float32),
    )
    buffer.dataset_dict['dones'][chronology[59::60]] = True
    return buffer, chronology


@pytest.mark.parametrize('write', [0, 7, 91])
def test_restore_separates_task_outcome_from_autonomy_and_checks_full_horizon(write):
    buffer, order = replay(write=write)
    # Both tasks succeed, but a human rescues the second episode.
    buffer.dataset_dict['episode_human_assisted'][order[60:]] = 1
    buffer.dataset_dict['is_hil'][order[85]] = True
    buffer.restore_success_marks()
    assert buffer.dataset_dict['is_success'].all()
    np.testing.assert_array_equal(buffer.sampleable_indices(success_only=True, vla_only=True), order[:11])
    assert not buffer.dataset_dict['vla_eligible'][order[60:]].any()
    # Reconstruction must not change when a checkpoint is restored again.
    buffer.restore_success_marks()
    np.testing.assert_array_equal(buffer.sampleable_indices(success_only=True, vla_only=True), order[:11])


def test_hold_steps_unknown_provenance_and_terminal_padding_are_not_vla_targets():
    buffer, order = replay()
    buffer.dataset_dict['vla_eligible'][20] = False  # a non-policy hold
    buffer.dataset_dict['episode_human_assisted'][60:] = -1  # legacy unknown provenance
    buffer.restore_success_marks()
    assert buffer.sampleable_indices(vla_only=True).size == 0
    short, _ = replay(49)
    short.dataset_dict['dones'][-1] = True
    short.restore_success_marks()
    assert short.sampleable_indices(vla_only=True).size == 0


def test_stale_eligibility_flags_cannot_admit_assisted_policy_segments():
    buffer, _ = replay()
    buffer.dataset_dict["is_success"][:] = True
    buffer.dataset_dict["episode_human_assisted"][:] = 1
    assert len(buffer.sampleable_indices()) > 0
    assert buffer.sampleable_indices(vla_only=True).size == 0


@pytest.mark.parametrize('assisted', [False, True])
def test_upload_derives_vla_labels_without_rewriting_task_success_or_rewards(assisted):
    observation = {'observation/state': np.zeros(7),
                   'observation/image': np.zeros((224, 224, 3), np.uint8),
                   'observation/wrist_image': np.zeros((224, 224, 3), np.uint8)}
    rows = [dict(observations=observation, next_observations=observation, actions=np.zeros(7),
                 rewards=float(i == 3), masks=float(i != 3), dones=i == 3,
                 is_hil=assisted and i == 2, source_time=1 + i / 20,
                 action_metadata=dict(control_source='human' if assisted and i == 2 else 'policy'))
            for i in range(4)]

    def operation(name, fields):
        if name == 'rtc_poll':
            return dict(episode_id='e', state='done', count=4)
        return dict(episode_id='e', offset=0, total=4, transitions=rows,
                    success=True, human_assisted=assisted, reward_events=[])

    result = collect_episode(NS(_call_operation=operation), 'env', None)
    assert result['success'] and result['human_assisted'] == assisted
    assert sum(r['rewards'] for r in rows) == 1
    assert all(r['episode_success'] for r in rows)
    assert all(r['episode_human_assisted'] == assisted for r in rows)
    assert all(r['vla_eligible'] == (not assisted) for r in rows)


def test_online_success_gate_skips_expert_sampling_without_blocking_rl():
    processor, calls = mixed_processor(online_available=False)
    processor.vla_allow_missing = True
    processor.replay_buffer.sampleable_indices = lambda **kw: np.arange(0 if kw.get('success_only') else 10)
    assert processor.update_blocked_reason() is None
    _, actor, _ = processor.next_batch(jax.random.PRNGKey(0))
    assert actor is None
    assert processor.actor_batch_info == dict(vla_expert_samples=0, vla_online_success_samples=0,
                                            vla_update=0, vla_batch_mode='no_online_success')
    assert ('critic', 1280) in calls
    assert not any(call[0] == 'expert' for call in calls)
    processor, _ = mixed_processor(online_available=False)
    processor.vla_allow_missing = True
    processor.vla_expert_pool = None
    _, actor, _ = processor.next_batch(jax.random.PRNGKey(0))
    assert actor is None and processor.actor_batch_info['vla_update'] == 0


def test_online_success_sampling_requires_autonomous_full_windows_when_configured():
    processor, calls = mixed_processor()
    processor.vla_autonomous_only = True
    processor.vla_allow_missing = True
    processor.next_batch(jax.random.PRNGKey(0))
    assert ('online_success', 48, dict(success_only=True, vla_only=True)) in calls
    assert ('expert', 16) in calls
    assert processor.actor_batch_info == dict(vla_expert_samples=16, vla_online_success_samples=48,
                                            vla_update=1, vla_batch_mode='mixed')


def test_missing_vla_stage_leaves_rng_and_actor_untouched():
    from expo_ft.agents.alg.expo_ft import EXPOLearner
    agent = NS(rng=object(), actor_train_state=object(), target_actor_params=object())
    owner = NS(actor_success_only=True)
    returned, info = EXPOLearner._vla_stage_jit.__wrapped__(owner, agent, {}, None)
    assert returned is agent and int(info['vla_updated']) == 0


def test_sampling_contract_rejects_old_or_mismatched_resume(tmp_path):
    kwargs = dict(autonomous_only=True, allow_missing=True)
    with pytest.raises(ValueError, match='new run'):
        bind_sampling_contract(tmp_path, **kwargs, resuming=True)
    bind_sampling_contract(tmp_path, **kwargs, resuming=False)
    bind_sampling_contract(tmp_path, **kwargs, resuming=True)
    with pytest.raises(ValueError, match='new run'):
        bind_sampling_contract(tmp_path, autonomous_only=True, allow_missing=False, resuming=True)
    path = tmp_path / 'vla_sampling.json'
    contract = json.loads(path.read_text())
    assert contract['missing_success'] == 'skip_until_online_success'
    contract.update(version=1, missing_success='expert_only_else_skip')
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match='new run'):
        bind_sampling_contract(tmp_path, **kwargs, resuming=True)

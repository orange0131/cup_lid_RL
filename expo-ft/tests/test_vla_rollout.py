import json
from types import SimpleNamespace as NS

from flax import struct
import jax
import numpy as np
import pytest

import expo_ft.agents  # noqa: F401
from single_franka import vla_rollout


@struct.dataclass
class State:
    params: object
    opt_state: object
    ema_params: object


def test_vla_sampler_uses_one_candidate_and_originating_state_without_optimizer():
    calls = []
    reference = np.arange(7, dtype=np.float32)

    def sample(inputs, **kwargs):
        calls.append(kwargs)
        assert inputs == {'test': True}
        assert kwargs['train_state'].opt_state == ()
        assert kwargs['train_state'].ema_params is None
        return np.full((1, 50, 7), 0.1, np.float32), 1.0

    def outputs(actions, *, reference_state):
        np.testing.assert_array_equal(reference_state, reference)
        return actions + reference_state

    actor = NS(
        infer_sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]),
        train_config=NS(data=NS(delta_action_mask=(True,) * 7)),
        process_raw_inputs=lambda obs, dim, size: {'test': True},
        sample_actions=sample, process_transformed_outputs=outputs,
    )
    state = State(np.ones(1), (np.ones(3),), np.ones(1))
    policy = vla_rollout.VlaOnlyPolicy(actor, state, seed=1, action_dim=7, resize_size=224)
    result = policy({'observation/state': reference})
    assert result.shape == (50, 7)
    np.testing.assert_allclose(result, np.broadcast_to(reference + 0.1, (50, 7)))
    assert len(calls) == 1 and calls[0]['num_samples'] == 1 and not calls[0]['train']
    assert state.ema_params is not None and len(state.opt_state) == 1


@pytest.mark.parametrize('discarded', [False, True])
def test_same_rtc_protocol_stops_at_episode_limit_without_home_or_training(monkeypatch, tmp_path, discarded):
    operations = []
    observation = {'observation/state': np.zeros(7),
                   'observation/image': np.zeros((224, 224, 3), np.uint8),
                   'observation/wrist_image': np.zeros((224, 224, 3), np.uint8)}
    rows = [dict(observations=observation, next_observations=observation,
                 actions=np.zeros(7), source_time=1 + i / 20, rewards=float(i == 1),
                 masks=float(i != 1), dones=i == 1, is_hil=False,
                 action_metadata=dict(control_source='policy')) for i in range(2)]

    class Client:
        def __init__(self, host, port, *, strict_rpc):
            assert strict_rpc and (host, port) == ('localhost', 8102)
            self.polls = 0

        def create_env(self, request):
            assert request['contract'] == {'same': 'contract'}
            return 'env', 'task'

        def reset(self, env_id):
            operations.append('reset')
            self.polls = 0

        def _call_operation(self, name, fields):
            operations.append(name)
            if name == 'rtc_poll':
                self.polls += 1
                if discarded:
                    return dict(episode_id='e', state='discarded', discard_reason='operator')
                if self.polls == 1:
                    return dict(episode_id='e', state='running',
                                inference=dict(request_id='request', observation=observation))
                return dict(episode_id='e', state='done', count=2)
            if name == 'rtc_episode':
                return dict(episode_id='e', offset=0, total=2, transitions=rows,
                            success=True, human_assisted=False, reward_events=[])
            assert name in ('rtc_result', 'rtc_ack', 'rtc_discard_ack')
            return {}

        def close(self):
            operations.append('close')

    monkeypatch.setattr(vla_rollout, 'EnvClient', Client)
    task = NS(control_contract=NS(to_dict=lambda: {'same': 'contract'}),
              deferred_reward_protocol=1, language_instruction='task',
              max_episode_steps=1200, task_reward=None)
    result = vla_rollout.run(lambda obs: np.zeros((50, 7)), task, host='localhost',
                            port=8102, episodes=1, output=tmp_path / 'result.json')
    assert result['status'] == 'completed' and len(result['episodes']) == 1
    assert result['training_updates'] == result['online_replay_transitions'] == 0
    assert result['automatic_home'] is False
    assert operations.count('reset') == 1
    assert operations.count('rtc_discard_ack' if discarded else 'rtc_ack') == 1
    assert operations[-1] == 'close'
    assert json.loads((tmp_path / 'result.json').read_text()) == result


def test_dry_run_does_not_open_transport(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError('robot transport must not open')

    monkeypatch.setattr(vla_rollout, 'EnvClient', forbidden)
    report = vla_rollout.run(None, None, host='localhost', port=8102,
                            episodes=1, output=tmp_path / 'result.json', dry_run=True)
    assert report['status'] == 'passed' and report['dry_run']

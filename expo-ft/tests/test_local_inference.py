import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from single_franka.local_inference import LocalPolicy


def test_local_policy_records_complete_inference_and_keeps_observation(tmp_path):
    observation = {'observation/state': np.arange(7, dtype=np.float32)}
    received = []

    def infer(request):
        received.append(request)
        request['added_by_model'] = True
        return {'actions': np.ones((50, 7), np.float32)}

    timing = tmp_path / 'timing.jsonl'
    policy = LocalPolicy(NS(infer=infer), timing)
    policy.phase = 'rollout'
    actions = policy(observation)
    assert actions.shape == (50, 7)
    assert 'added_by_model' not in observation
    np.testing.assert_array_equal(received[0]['observation/state'], observation['observation/state'])
    row = json.loads(timing.read_text())
    assert row['phase'] == 'rollout' and row['call'] == 1
    assert row['inference_total_s'] > 0


@pytest.mark.parametrize('actions', [np.zeros((50, 32)), np.full((50, 7), np.nan)])
def test_local_policy_rejects_invalid_physical_actions(tmp_path, actions):
    policy = LocalPolicy(NS(infer=lambda _: {'actions': actions}), tmp_path / 'timing.jsonl')
    with pytest.raises(ValueError, match='finite 50x7'):
        policy({})
    assert not (tmp_path / 'timing.jsonl').exists()


def test_rtc_service_can_import_without_training_dependencies():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, '-c',
         'import sys; from single_franka.vla_rollout import run; '
         'assert "expo_ft.agents" not in sys.modules; '
         'assert "tensorflow_probability" not in sys.modules'],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

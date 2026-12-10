from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from lia_policies.pi05_single_franka.transport import packb, unpackb
from lia_workbench.experiments.expo_episode_transport import encode_page


def assert_exact(left, right):
    if isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray)
        assert left.shape == right.shape and left.dtype == right.dtype
        assert left.tobytes() == right.tobytes()
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_exact(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_exact(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("count", [1, 14, 32])
@pytest.mark.parametrize("continuous", [True, False])
def test_real_wire_roundtrip_preserves_every_pixel_state_action_and_reward(monkeypatch, count, continuous):
    server = Path(__file__).resolve().parents[2].parent / "expo-ft"
    if not (server / "single_franka/episode_transport.py").exists():
        pytest.skip("requires sibling EXPO checkout")
    monkeypatch.syspath_prepend(str(server))
    from single_franka.episode_transport import decode_page

    rng = np.random.default_rng(13)

    def observation(i):
        return {
            "observation/state": np.array([i, -0.0, 0, 1, 2, 3, 4], np.float64),
            "observation/image": rng.integers(0, 256, (224, 224, 3), np.uint8),
            "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), np.uint8),
            "prompt": "put the cap on the cup",
        }

    observations = [observation(i) for i in range(count + 1)]
    rows = [dict(
        observations=deepcopy(observations[i]),
        next_observations=deepcopy(observations[i + 1]) if continuous else observation(i + 10),
        actions=rng.normal(size=7).astype(np.float32), is_hil=bool(i % 2),
        source_time=10 + i / 20, masks=float(i != count - 1), dones=i == count - 1,
        rewards=0.83 if i == count - 1 else -0.01,
        action_metadata={"reward_provenance": {"source": "jev", "probability": 0.83}},
    ) for i in range(count)]
    page = unpackb(packb(encode_page(rows)))
    assert len(page["observations"]) == (count + 1 if continuous else count * 2)
    assert_exact(rows, decode_page(page))


def test_encoding_rejects_unbounded_page_and_changed_image_shape():
    with pytest.raises(ValueError, match="length"):
        encode_page([])
    with pytest.raises(ValueError, match="length"):
        encode_page([{}] * 33)
    with pytest.raises(ValueError, match="image"):
        encode_page([dict(observations={"observation/image": np.zeros((20, 20, 3), np.uint8)})])

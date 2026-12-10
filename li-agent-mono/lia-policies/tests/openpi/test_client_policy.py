from types import SimpleNamespace
import numpy as np
import pytest
from inspect_robots.types import Observation
from lia_policies.openpi import LiberoPolicy


def test_real_reply_chunk_is_preserved_and_input_has_native_proprioception():
    reply = np.linspace(-0.8, 0.8, 70, dtype=np.float32).reshape(10, 7)
    captured, events = [], []

    class Client:
        def infer(self, request):
            captured.append(request)
            return {"actions": reply, "policy_timing": {"infer_ms": 23.0}}

    info = SimpleNamespace(
        action_space=SimpleNamespace(shape=(7,)),
        observation_space=None,
        control_hz=20.0,
    )
    policy = LiberoPolicy(info, client=Client(), on_inference=events.append)
    observation = Observation(
        images={
            "agentview": np.ones((256, 256, 3), dtype=np.uint8),
            "wrist": np.ones((256, 256, 3), dtype=np.uint8),
        },
        state={"libero_state": np.arange(8, dtype=float)},
        instruction="put the bowl on the plate",
        state_time=3.0,
        image_times={"agentview": 2.98, "wrist": 2.99},
    )
    chunk = policy.act(observation)
    assert len(chunk.actions) == 5
    np.testing.assert_array_equal(chunk.actions[0].data, reply[0])
    np.testing.assert_array_equal(captured[0]["observation/state"], np.arange(8))
    assert captured[0]["observation/image"].shape == (224, 224, 3)
    assert [e["status"] for e in events] == ["started", "succeeded"]
    assert chunk.meta["inference_id"] == events[-1]["inference_id"]
    assert events[-1]["source_image_times_s"] == observation.image_times


@pytest.mark.parametrize("response", [np.zeros((4, 7)), np.full((10, 7), np.nan)])
def test_invalid_inference_is_recorded_then_fails_without_scripted_actions(response):
    events = []
    client = SimpleNamespace(infer=lambda request: {"actions": response})
    info = SimpleNamespace(
        action_space=SimpleNamespace(shape=(7,)),
        observation_space=None,
        control_hz=20.0,
    )
    policy = LiberoPolicy(info, client=client, on_inference=events.append)
    observation = Observation(
        images={
            k: np.zeros((224, 224, 3), dtype=np.uint8) for k in ("agentview", "wrist")
        },
        state={"libero_state": np.zeros(8)},
        instruction="put bowl on plate",
        state_time=1.0,
        image_times={"agentview": 1.0, "wrist": 1.0},
    )
    with pytest.raises(ValueError, match="finite"):
        policy.act(observation)
    assert [e["status"] for e in events] == ["started", "failed"]
    assert events[-1]["output"]["actions"] is response

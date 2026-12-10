from types import SimpleNamespace
import numpy as np
import pytest
from inspect_robots.types import Observation
from lia_policies.rgbdwam import RgbdWamPolicy


class Client:
    def __init__(self):
        self.frames, self.predictions = [], 0

    def reset(self):
        self.frames.clear()

    def update(self, observation):
        self.frames.append(observation.extra["frame_index"])

    def predict(self):
        self.predictions += 1
        return np.tile(np.arange(16, dtype=float), (32, 1)) * np.array(
            [1] * 7 + [0] + [1] * 7 + [0]
        )


def observation(index):
    return Observation(
        state={"joint_position": np.zeros(16)},
        state_time=index / 30,
        extra={"frame_index": index},
    )


def test_every_observation_reaches_runtime_between_replans():
    client = Client()
    policy = RgbdWamPolicy(
        SimpleNamespace(
            action_space=SimpleNamespace(shape=(16,)),
            observation_space=None,
            control_hz=30,
        ),
        client=client,
    )
    policy.reset(None)
    actions = [policy.act(observation(i)).actions[0] for i in range(65)]
    assert client.frames == list(range(65))
    assert client.predictions == 3
    assert [a.meta["chunk_index"] for a in actions] == list(range(32)) * 2 + [0]
    assert len({a.meta["inference_id"] for a in actions}) == 3


def test_invalid_model_response_fails_without_action():
    client = Client()
    client.predict = lambda: np.full((32, 16), 0.5)
    policy = RgbdWamPolicy(
        SimpleNamespace(
            action_space=SimpleNamespace(shape=(16,)),
            observation_space=None,
            control_hz=30,
        ),
        client=client,
    )
    policy.reset(None)
    with pytest.raises(ValueError, match="binary"):
        policy.act(observation(0))


def test_reset_discards_chunk_and_restarts_history():
    client = Client()
    policy = RgbdWamPolicy(
        SimpleNamespace(
            action_space=SimpleNamespace(shape=(16,)),
            observation_space=None,
            control_hz=30,
        ),
        client=client,
    )
    policy.act(observation(0))
    policy.act(observation(1))
    policy.reset(None)
    action = policy.act(observation(0)).actions[0]
    assert client.frames == [0]
    assert client.predictions == 2
    assert action.meta["chunk_index"] == 0


def test_one_observation_per_step_even_when_camera_frame_repeats():
    client, receipts = Client(), []
    prepared = []

    def prepare(obs):
        prepared.append(obs)
        return obs

    policy = RgbdWamPolicy(
        SimpleNamespace(
            action_space=SimpleNamespace(shape=(16,)),
            observation_space=None,
            control_hz=30,
        ),
        client=client,
        prepare_observation=prepare,
        replan_steps=2,
        on_inference=receipts.append,
    )
    policy.reset(None)
    obs = observation(99)
    for _ in range(3):
        policy.act(obs)
    assert client.frames == [0, 1, 2]
    assert prepared == [obs, obs, obs]
    assert obs.extra["frame_index"] == 99
    assert [e["frame_index"] for e in receipts if e["status"] == "started"] == [0, 2]
    policy.reset(None)
    policy.act(obs)
    assert client.frames == [0]


def test_failed_inference_is_reported_and_returns_no_chunk():
    client, events = Client(), []

    def fail():
        raise RuntimeError("model unavailable")

    client.predict = fail
    policy = RgbdWamPolicy(
        SimpleNamespace(
            action_space=SimpleNamespace(shape=(16,)),
            observation_space=None,
            control_hz=30,
        ),
        client=client,
        on_inference=events.append,
    )
    with pytest.raises(RuntimeError, match="model unavailable"):
        policy.act(observation(0))
    assert [event["status"] for event in events] == ["started", "failed"]


def test_runtime_rejects_a_skipped_execution_step_before_preprocessing(monkeypatch):
    import sys
    from lia_policies.rgbdwam.runtime import BundleRuntime

    monkeypatch.setitem(
        sys.modules, "wuji_runtime", SimpleNamespace(depth_to_mm=lambda d, u: d)
    )
    client = BundleRuntime.__new__(BundleRuntime)
    client._last_index = 0
    obs = observation(2)
    with pytest.raises(ValueError, match="execution step"):
        client.update(obs)


@pytest.mark.parametrize("timestamp", [np.nan, np.inf])
def test_runtime_rejects_nonfinite_timestamps(monkeypatch, timestamp):
    import sys
    from lia_policies.rgbdwam.runtime import BundleRuntime

    monkeypatch.setitem(
        sys.modules, "wuji_runtime", SimpleNamespace(depth_to_mm=lambda d, u: d)
    )
    client = BundleRuntime.__new__(BundleRuntime)
    client._last_index, client._last_time = None, None
    obs = Observation(
        state_time=0.0, image_times={"head": timestamp}, extra={"frame_index": 0}
    )
    with pytest.raises(ValueError, match="timestamp"):
        client.update(obs)


def test_runtime_uses_supplied_depth_without_refinement(monkeypatch):
    import sys
    from unittest.mock import Mock
    from lia_policies.rgbdwam.runtime import BundleRuntime

    convert = Mock(side_effect=lambda d, unit: np.rint(d * 1000).astype(np.uint16))
    monkeypatch.setitem(
        sys.modules, "wuji_runtime", SimpleNamespace(depth_to_mm=convert)
    )
    client = BundleRuntime.__new__(BundleRuntime)
    client.runtime = SimpleNamespace(texts={"test"})
    client.contract = Mock()
    client._on_processed = None
    client.reset()
    rgb = np.zeros((2, 3, 3), np.uint8)
    depth = np.full((2, 3), 0.7, np.float32)
    state = np.zeros(16)
    client.update(
        Observation(
            images={"head": rgb},
            state={"joint_position": state},
            state_time=0.0,
            image_times={"head": 0.0},
            instruction="test",
            extra={"frame_index": 0, "depth_m": depth},
        )
    )
    args = client.contract.update.call_args.args
    np.testing.assert_array_equal(args[1], np.full((2, 3), 700, np.uint16))
    assert args[3] == 0
    convert.assert_called_once()


def test_runtime_accepts_20fps_jitter_repeated_frames_and_inference_pauses(monkeypatch):
    import sys
    from unittest.mock import Mock
    from lia_policies.rgbdwam.runtime import BundleRuntime

    monkeypatch.setitem(
        sys.modules, "wuji_runtime", SimpleNamespace(depth_to_mm=lambda d, unit: d)
    )
    client = BundleRuntime.__new__(BundleRuntime)
    client.runtime = SimpleNamespace(texts={"test"})
    client.contract = Mock()
    client._on_processed = None
    client.reset()
    image_times = [0.0, 0.0, 0.051, 0.099, 0.099, 0.151, 0.9]
    for step, stamp in enumerate(image_times):
        client.update(
            Observation(
                images={"head": np.zeros((2, 3, 3), np.uint8)},
                state={"joint_position": np.zeros(16)},
                state_time=stamp + 0.035,
                image_times={"head": stamp},
                instruction="test",
                extra={"frame_index": step, "depth_m": np.ones((2, 3), np.float32)},
            )
        )
    assert [call.args[3] for call in client.contract.update.call_args_list] == list(
        range(7)
    )

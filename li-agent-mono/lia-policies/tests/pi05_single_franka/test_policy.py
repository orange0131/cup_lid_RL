from dataclasses import replace
import hashlib
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
from inspect_robots import (
    ActionSemantics,
    Box,
    CameraSpec,
    EmbodimentInfo,
    ObservationSpace,
    StateField,
    StateSpec,
)
from inspect_robots.scene import Scene
from inspect_robots.types import Observation

from lia_policies.pi05_single_franka import Pi05SingleFrankaPolicy, SingleFrankaConfig
from lia_policies.pi05_single_franka.client import letterbox
from lia_policies.pi05_single_franka.protocol import (
    JOINT_NAMES,
    PROMPT,
    validate_metadata,
)

Q = np.array([0.0, 0.5, -0.5, -1.5, -1.0, 2.5, 1.5])


def metadata(cfg):
    return {
        "contract": {
            "contract_version": 2,
            "config": cfg.config_name,
            "checkpoint": cfg.checkpoint_ref,
            "asset_id": cfg.asset_id,
            "physical_action_dim": 7,
            "action_dim": 32,
            "action_horizon": cfg.horizon,
            "pi05": True,
            "discrete_state_input": True,
            "prompt_source": "dataset.meta/tasks.jsonl",
            "prompt_sha256": hashlib.sha256(cfg.prompt.encode()).hexdigest(),
        }
    }


def info(labels=JOINT_NAMES):
    return EmbodimentInfo(
        "left",
        Box(
            (7,),
            np.full(7, -4.0),
            np.full(7, 5.0),
            ActionSemantics("joint_pos", dim_labels=labels),
        ),
        ObservationSpace(
            cameras=(CameraSpec("cam0", 400, 640, 3), CameraSpec("cam1", 530, 848, 3)),
            state=StateSpec((StateField("joint_pos", (7,), "rad"),)),
        ),
        control_hz=20.0,
    )


def observation(stamp=10.0, q=Q):
    return Observation(
        images={
            "cam0": np.full((400, 640, 3), 73, dtype=np.uint8),
            "cam1": np.full((530, 848, 3), 99, dtype=np.uint8),
        },
        state={"joint_pos": np.array(q, copy=True)},
        instruction=PROMPT,
        state_time=stamp,
        image_times={"cam0": stamp, "cam1": stamp},
    )


class Client:
    def __init__(self, cfg, gate=None):
        self.cfg, self.gate = cfg, gate
        self.requests = []
        self.started = threading.Event()
        self.reply = np.tile(Q + 0.01, (50, 1))
        self.error = None
        self.closed = False

    def get_server_metadata(self):
        return metadata(self.cfg)

    def infer(self, request):
        self.requests.append(request)
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(2.0)
        if self.error:
            raise self.error
        return {"actions": self.reply}

    def reset(self):
        pass

    def close(self):
        self.closed = True
        if self.gate is not None:
            self.gate.set()


def make(**options):
    cfg = SingleFrankaConfig("test://7499", **options)
    client = Client(cfg)
    policy = Pi05SingleFrankaPolicy(
        info(), client=client, config=cfg, source_now=lambda: 10.0
    )
    return policy, client


@pytest.mark.parametrize(
    "key,value",
    [
        ("physical_action_dim", 54),
        ("action_dim", 7),
        ("action_horizon", 49),
        ("checkpoint", "other"),
        ("asset_id", "other"),
        ("pi05", 1),
        ("prompt_sha256", "x"),
        ("prompt_source", "tasks.parquet"),
    ],
)
def test_server_contract_rejects_other_model_or_prompt(key, value):
    cfg = SingleFrankaConfig("test://7499")
    actual = metadata(cfg)
    actual["contract"][key] = value
    with pytest.raises(ValueError, match="contract mismatch"):
        validate_metadata(actual, cfg)


def test_input_letterbox_and_named_joint_reordering():
    cfg = SingleFrankaConfig("test://7499")
    client = Client(cfg)
    policy = Pi05SingleFrankaPolicy(
        info(tuple(reversed(JOINT_NAMES))),
        client=client,
        config=cfg,
        source_now=lambda: 10.0,
    )
    try:
        result = policy.infer_chunk(observation(q=Q[::-1]))
        assert result.shape == (50, 7)
        request = client.requests[0]
        np.testing.assert_array_equal(
            request["observation/state"], Q.astype(np.float32)
        )
        assert set(request) == {
            "observation/state",
            "observation/image",
            "observation/wrist_image",
            "prompt",
        }
        assert request["observation/image"].shape == (224, 224, 3)
        assert np.all(request["observation/image"][:42] == 0)
        assert np.all(request["observation/image"][42:182] == 73)
        assert np.all(request["observation/wrist_image"][42:182] == 99)
        assert request["prompt"] == PROMPT
    finally:
        policy.close()


@pytest.mark.parametrize("shape", [(49, 7), (50, 8), (0, 7)])
def test_model_output_requires_exact_physical_shape(shape):
    policy, client = make()
    client.reply = np.zeros(shape)
    try:
        with pytest.raises(ValueError, match="finite"):
            policy.infer_chunk(observation())
    finally:
        policy.close()


@pytest.mark.parametrize("stamp", [9.0, 10.1, float("nan")])
def test_source_timestamp_validation_before_inference(stamp):
    policy, client = make()
    sample = observation()
    sample.image_times["cam1"] = stamp
    try:
        with pytest.raises(ValueError, match="timestamp"):
            policy.act(sample)
        assert not client.requests
    finally:
        policy.close()


def test_async_inference_does_not_block_steps_and_close_interrupts_recv():
    policy, client = make()
    gate = client.gate = threading.Event()
    try:
        start = time.monotonic()
        first = policy.act(observation())
        assert time.monotonic() - start < 0.2
        np.testing.assert_array_equal(first.actions[0].data, Q)
        assert client.started.wait(1.0)
        start = time.monotonic()
        policy.act(observation())
        assert time.monotonic() - start < 0.2
        assert not gate.is_set()
    finally:
        policy.close()
    assert client.closed and not policy._worker.is_alive()


def test_latest_observation_slot_overwrites_intermediate_inputs():
    policy, client = make(min_infer_interval_s=0.001)
    client.gate = threading.Event()
    try:
        policy.act(observation(9.90))
        assert client.started.wait(1.0)
        policy.act(observation(9.95, Q + 0.02))
        policy.act(observation(10.0, Q + 0.03))
        client.gate.set()
        deadline = time.monotonic() + 1.0
        while len(client.requests) < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(client.requests) == 2
        np.testing.assert_allclose(client.requests[1]["observation/state"], Q + 0.03)
    finally:
        policy.close()


def test_latency_drop_stale_rejection_and_speed_scaled_interpolation(monkeypatch):
    clock = NS(now=100.0)
    monkeypatch.setattr(
        "lia_policies.pi05_single_franka.client.time.monotonic", lambda: clock.now
    )
    policy, client = make(speed_scale=0.25, execute_steps=12)
    receipt = {"inference_id": "i"}
    actions = np.tile(Q + 0.04, (50, 1))
    try:
        assert not policy._select((actions, receipt, 98.0), Q, 100.0)
        assert policy._select((actions, receipt, 99.3), Q, 100.0)
        assert policy._plan_meta["drop_steps"] == 4
        assert policy._duration == pytest.approx(2.4)
        policy._previous = Q.copy()
        clock.now = 100.1
        result = policy.act(observation()).actions[0].data
        np.testing.assert_allclose(result, Q + 0.02)
    finally:
        policy.close()


def test_starvation_and_inference_failure_abort(monkeypatch):
    clock = NS(now=100.0)
    monkeypatch.setattr(
        "lia_policies.pi05_single_franka.client.time.monotonic", lambda: clock.now
    )
    policy, client = make(execute_steps=1, starvation_timeout_s=0.1)
    client.gate = threading.Event()
    try:
        policy._select((client.reply, {"inference_id": "i"}, 100.0), Q, 100.0)
        policy.act(observation())
        clock.now = 100.1
        policy.act(observation())
        clock.now = 100.3
        with pytest.raises(TimeoutError, match="starvation"):
            policy.act(observation())
    finally:
        policy.close()
    policy, client = make()
    try:
        policy._error = ValueError("bad reply")
        with pytest.raises(RuntimeError, match="inference failed"):
            policy.act(observation())
    finally:
        policy.close()


def test_envelope_faults_after_three_rejected_chunks():
    policy, client = make()
    ready = np.full((50, 7), 100.0), {"inference_id": "i"}, time.monotonic()
    try:
        assert not policy._select(ready, Q, time.monotonic())
        assert not policy._select(ready, Q, time.monotonic())
        with pytest.raises(ValueError, match="three model chunks"):
            policy._select(ready, Q, time.monotonic())
    finally:
        policy.close()


@pytest.mark.parametrize(
    "options",
    [
        {"speed_scale": 2.0},
        {"control_hz": 10.0},
        {"execute_steps": 51},
        {"horizon": 0},
        {"max_chunk_age_s": float("nan")},
    ],
)
def test_invalid_config(options):
    with pytest.raises(ValueError):
        SingleFrankaConfig("test://7499", **options)


def test_invalidation_discards_response_from_before_operator_handoff():
    gate = threading.Event()
    cfg = SingleFrankaConfig("test://7499")
    remote = Client(cfg, gate)
    policy = Pi05SingleFrankaPolicy(
        info(), client=remote, config=cfg, source_now=lambda: 10.0
    )
    try:
        policy.reset(Scene("cap", PROMPT))
        assert policy.submit_observation(observation())
        assert not policy.submit_observation(observation())
        assert remote.started.wait(1)
        policy.invalidate()
        gate.set()
        deadline = time.monotonic() + 1
        while policy.client.requests == [] and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        assert policy.take_ready() is None
        policy.submit_observation(observation())
        ready = None
        deadline = time.monotonic() + 1
        while ready is None and time.monotonic() < deadline:
            ready = policy.take_ready()
            time.sleep(0.01)
        assert ready is not None and len(remote.requests) == 2
    finally:
        gate.set()
        policy.close()

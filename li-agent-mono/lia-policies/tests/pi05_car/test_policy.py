from __future__ import annotations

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
from inspect_robots.types import Observation

from lia_policies.pi05_car import Pi05CarPolicy
from lia_policies.pi05_car.protocol import (
    MODEL_ACTION_REPRESENTATION,
    MODEL_JOINT_NAMES,
    MONO_JOINT_NAMES,
    MONO_TO_MODEL_JOINT_NAME,
    PI05_LEFT_ARM_JOINTS,
    PI05_RIGHT_ARM_JOINTS,
    Pi05CarConfig,
    model_to_mono,
    mono_to_model,
)


HAND_SUFFIXES = (
    "thumb_cmc_flex",
    "thumb_cmc_abd",
    "thumb_mcp",
    "thumb_ip",
    "index_finger_mcp_flex",
    "index_finger_mcp_abd",
    "index_finger_pip",
    "index_finger_dip",
    "middle_finger_mcp_flex",
    "middle_finger_mcp_abd",
    "middle_finger_pip",
    "middle_finger_dip",
    "ring_finger_mcp_flex",
    "ring_finger_mcp_abd",
    "ring_finger_pip",
    "ring_finger_dip",
    "pinky_mcp_flex",
    "pinky_mcp_abd",
    "pinky_pip",
    "pinky_dip",
)
LEFT_ARM = tuple(f"left_fr3v2_joint{index}" for index in range(1, 8))
RIGHT_ARM = tuple(f"right_fr3v2_joint{index}" for index in range(1, 8))
LEFT_HAND = tuple(f"l_{suffix}" for suffix in HAND_SUFFIXES)
RIGHT_HAND = tuple(f"r_{suffix}" for suffix in HAND_SUFFIXES)

SERVER_METADATA = {
    "config": "pi05_fr3_wuji",
    "action_dim": 54,
    "action_horizon": 50,
    "source_hz": 30.0,
    "action_order": ["left_arm_7", "left_hand_20", "right_arm_7", "right_hand_20"],
    "hardware_output": False,
    "checkpoint": "test://checkpoint",
    "checkpoint_manifest_sha256": "a" * 64,
    "normalization_sha256": "b" * 64,
    "action_representation": MODEL_ACTION_REPRESENTATION,
    "warmed_up": True,
}
CAMERA_SHAPES = {
    "cam0": (400, 640, 3),
    "cam1": (480, 640, 3),
    "cam2": (480, 640, 3),
}


class FakeClient:
    def __init__(self, actions: np.ndarray, metadata: dict | None = None):
        self.actions = actions
        self.metadata = dict(SERVER_METADATA if metadata is None else metadata)
        self.requests = []
        self.reset_calls = 0

    def get_server_metadata(self):
        return self.metadata

    def infer(self, request):
        self.requests.append(request)
        return {"actions": self.actions}

    def reset(self):
        self.reset_calls += 1


def _info(
    *,
    labels=MONO_JOINT_NAMES,
    cameras=("cam0", "cam1", "cam2"),
    name="franka_wuji",
    environment_id="car",
    control_hz=30.0,
    capabilities=frozenset(("self_paced",)),
):
    return EmbodimentInfo(
        name,
        Box(
            (54,),
            low=np.full(54, -10.0),
            high=np.full(54, 10.0),
            semantics=ActionSemantics("joint_pos", dim_labels=tuple(labels)),
        ),
        ObservationSpace(
            cameras=tuple(CameraSpec(name, *CAMERA_SHAPES[name]) for name in cameras),
            state=StateSpec((StateField("joint_position", (54,), "rad"),)),
        ),
        control_hz=control_hz,
        is_simulated=False,
        capabilities=capabilities,
        environment_id=environment_id,
    )


def _config(**overrides):
    values = {
        "checkpoint_ref": "test://checkpoint",
        "model_action_hz": 30.0,
        "replan_interval": 20,
        "checkpoint_manifest_sha256": "a" * 64,
        "normalization_sha256": "b" * 64,
        **overrides,
    }
    return Pi05CarConfig(**values)


def _observation():
    images = {
        name: np.full(shape, fill_value=index, dtype=np.uint8)
        for index, (name, shape) in enumerate(CAMERA_SHAPES.items(), start=1)
    }
    return Observation(
        images=images,
        state={"joint_position": np.arange(54, dtype=np.float64)},
        instruction="pick the tomatoes",
        state_time=10.0,
        image_times={"cam0": 9.97, "cam1": 9.98, "cam2": 9.99},
    )


def test_joint_names_and_bidirectional_layout_are_the_explicit_contract():
    assert MONO_JOINT_NAMES == LEFT_ARM + RIGHT_ARM + LEFT_HAND + RIGHT_HAND
    assert PI05_LEFT_ARM_JOINTS == tuple(
        f"left_fr3_joint{index}" for index in range(1, 8)
    )
    assert PI05_RIGHT_ARM_JOINTS == tuple(
        f"right_fr3_joint{index}" for index in range(1, 8)
    )
    assert (
        MODEL_JOINT_NAMES
        == PI05_LEFT_ARM_JOINTS + LEFT_HAND + PI05_RIGHT_ARM_JOINTS + RIGHT_HAND
    )
    assert MONO_TO_MODEL_JOINT_NAME["left_fr3v2_joint1"] == "left_fr3_joint1"
    assert MONO_TO_MODEL_JOINT_NAME["l_thumb_cmc_flex"] == "l_thumb_cmc_flex"

    mono_values = np.arange(54)
    model_values = np.arange(54)
    np.testing.assert_array_equal(
        mono_to_model(mono_values),
        np.concatenate(
            (
                mono_values[0:7],
                mono_values[14:34],
                mono_values[7:14],
                mono_values[34:54],
            )
        ),
    )
    np.testing.assert_array_equal(
        model_to_mono(model_values),
        np.concatenate(
            (
                model_values[0:7],
                model_values[27:34],
                model_values[7:27],
                model_values[34:54],
            )
        ),
    )
    np.testing.assert_array_equal(
        model_to_mono(mono_to_model(mono_values)), mono_values
    )

    reversed_mono_names = tuple(reversed(MONO_JOINT_NAMES))
    np.testing.assert_array_equal(
        mono_to_model(mono_values[::-1], reversed_mono_names),
        mono_to_model(mono_values),
    )
    np.testing.assert_array_equal(
        model_to_mono(model_values, reversed_mono_names),
        model_to_mono(model_values)[::-1],
    )


def test_policy_builds_native_three_camera_request_and_maps_full_action_chunk():
    reply = np.arange(50 * 54, dtype=np.float32).reshape(50, 54)
    client = FakeClient(reply)
    events = []
    policy = Pi05CarPolicy(
        _info(), client=client, config=_config(), on_inference=events.append
    )

    observation = _observation()
    chunk = policy.act(observation)

    assert len(client.requests) == 1
    request = client.requests[0]
    assert set(request) == {
        "observation/image",
        "observation/left_wrist_image",
        "observation/right_wrist_image",
        "observation/state",
        "prompt",
    }
    np.testing.assert_array_equal(
        request["observation/image"], observation.images["cam0"]
    )
    np.testing.assert_array_equal(
        request["observation/left_wrist_image"], observation.images["cam1"]
    )
    np.testing.assert_array_equal(
        request["observation/right_wrist_image"], observation.images["cam2"]
    )
    assert request["observation/image"].shape == (400, 640, 3)
    assert request["observation/left_wrist_image"].shape == (480, 640, 3)
    assert request["observation/right_wrist_image"].shape == (480, 640, 3)
    np.testing.assert_array_equal(
        request["observation/state"], mono_to_model(observation.state["joint_position"])
    )
    assert request["prompt"] == "pick the tomatoes"

    assert len(chunk.actions) == 50
    assert chunk.control_hz == 30.0
    assert policy.info.control_hz == 30.0
    assert policy.info.checkpoint == "test://checkpoint"
    assert policy.config.replan_interval == 20
    assert events[-1]["embodiment_control_hz"] == 30.0
    assert events[-1]["model_action_hz"] == 30.0
    assert events[-1]["replan_interval"] == 20
    assert [event["status"] for event in events] == ["started", "succeeded"]
    np.testing.assert_array_equal(
        np.stack([action.data for action in chunk.actions]),
        model_to_mono(reply),
    )
    assert all(action.data.dtype == np.float32 for action in chunk.actions)

    policy.reset(object())
    assert client.reset_calls == 1


def test_policy_rejects_joint_labels_that_are_not_the_mono_joint_set():
    labels = (*MONO_JOINT_NAMES[:-1], MONO_JOINT_NAMES[0])
    client = FakeClient(np.zeros((50, 54), dtype=np.float32))
    with pytest.raises(ValueError, match="joint|label|54"):
        Pi05CarPolicy(_info(labels=labels), client=client, config=_config())


@pytest.mark.parametrize("shape", [(800, 1280, 3), (720, 1280, 3), (240, 320, 3)])
def test_native_camera_resolution_reaches_model_preprocessing_unchanged(shape):
    from dataclasses import replace

    info = _info()
    info = replace(
        info,
        observation_space=replace(
            info.observation_space,
            cameras=tuple(CameraSpec(name, *shape) for name in CAMERA_SHAPES),
        ),
    )
    client = FakeClient(np.zeros((50, 54), dtype=np.float32))
    events = []
    policy = Pi05CarPolicy(
        info, client=client, config=_config(), on_inference=events.append
    )
    observation = _observation()
    for index, name in enumerate(CAMERA_SHAPES):
        observation.images[name] = np.full(shape, index + 1, dtype=np.uint8)
        observation.images[name].flags.writeable = False
    times = dict(observation.image_times)

    policy.act(observation)

    for name, field in zip(
        CAMERA_SHAPES, ("image", "left_wrist_image", "right_wrist_image"), strict=True
    ):
        assert client.requests[0]["observation/" + field] is observation.images[name]
        assert (
            policy.info.observation_space.cameras[
                tuple(CAMERA_SHAPES).index(name)
            ].height
            == shape[0]
        )
    assert observation.image_times == events[0]["source_image_times_s"] == times


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((0, 10, 3), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
    ],
)
def test_policy_rejects_malformed_rgb_before_inference(image):
    client = FakeClient(np.zeros((50, 54), dtype=np.float32))
    policy = Pi05CarPolicy(_info(), client=client, config=_config())
    observation = _observation()
    observation.images["cam0"] = image
    with pytest.raises(ValueError, match="RGB"):
        policy.act(observation)
    assert not client.requests


def test_policy_rejects_embodiment_without_the_third_training_camera():
    client = FakeClient(np.zeros((50, 54), dtype=np.float32))
    with pytest.raises(ValueError, match="cam2|camera"):
        Pi05CarPolicy(_info(cameras=("cam0", "cam1")), client=client, config=_config())


@pytest.mark.parametrize(
    "info",
    [
        pytest.param(_info(name="other"), id="robot-type"),
        pytest.param(_info(environment_id="other"), id="robot-instance"),
    ],
)
def test_policy_accepts_matching_contract_regardless_of_robot_identity(info):
    client = FakeClient(np.zeros((50, 54), dtype=np.float32))
    policy = Pi05CarPolicy(info, client=client, config=_config())
    assert len(policy.act(_observation()).actions) == 50


def test_policy_maps_observation_and_actions_in_declared_joint_order():
    labels = tuple(reversed(MONO_JOINT_NAMES))
    reply = np.arange(50 * 54, dtype=np.float32).reshape(50, 54)
    client = FakeClient(reply)
    policy = Pi05CarPolicy(_info(labels=labels), client=client, config=_config())
    observation = _observation()
    observation.state["joint_position"] = observation.state["joint_position"][::-1]
    chunk = policy.act(observation)
    np.testing.assert_array_equal(
        client.requests[0]["observation/state"], mono_to_model(np.arange(54))
    )
    np.testing.assert_array_equal(
        np.stack([a.data for a in chunk.actions]), model_to_mono(reply, labels)
    )


@pytest.mark.parametrize(
    "capabilities", [frozenset(), frozenset({"self_paced"}), frozenset({"seedable"})]
)
@pytest.mark.parametrize("control_hz", [None, 2.0, 20.0, 30.0])
def test_composition_uses_inspect_compatibility_without_capability_gates(
    capabilities, control_hz
):
    from types import SimpleNamespace
    from inspect_robots.compat import check_compatibility

    info = _info(capabilities=capabilities, control_hz=control_hz)
    client = FakeClient(np.zeros((50, 54), dtype=np.float32))
    policy = Pi05CarPolicy(info, client=client, config=_config())
    report = check_compatibility(policy, SimpleNamespace(info=info))
    assert report.ok
    assert [issue.code for issue in report.warnings] == (
        ["control_rate"] if control_hz is not None and control_hz != 30.0 else []
    )
    assert policy.info.control_hz == 30.0
    assert policy.act(_observation()).control_hz == 30.0


def test_mock_embodiment_can_bind_pi05_without_special_adapter():
    from types import SimpleNamespace
    from inspect_robots.compat import assert_compatible

    body = SimpleNamespace(info=_info())
    assert body.info.capabilities == frozenset({"self_paced"})
    policy = Pi05CarPolicy(
        body.info,
        client=FakeClient(np.zeros((50, 54), dtype=np.float32)),
        config=_config(),
    )
    assert assert_compatible(policy, body).ok


def test_policy_rejects_an_incomplete_inference_client_at_construction():
    class MetadataOnly:
        def get_server_metadata(self):
            return SERVER_METADATA

    with pytest.raises(TypeError, match="infer|reset"):
        Pi05CarPolicy(_info(), client=MetadataOnly(), config=_config())


@pytest.mark.parametrize(
    "metadata_update",
    [
        {"config": "other"},
        {"action_dim": 53},
        {"action_horizon": 49},
        {"source_hz": 20},
        {
            "action_order": [
                "left_arm_7",
                "right_arm_7",
                "left_hand_20",
                "right_hand_20",
            ]
        },
        {"hardware_output": True},
        {"hardware_output": 0},
        {"checkpoint": "test://other"},
        {"checkpoint_manifest_sha256": "not-a-digest"},
        {"normalization_sha256": "not-a-digest"},
        {"action_representation": "joint_delta"},
        {"warmed_up": False},
        {"warmed_up": 1},
    ],
)
def test_policy_rejects_incompatible_server_metadata(metadata_update):
    metadata = {**SERVER_METADATA, **metadata_update}
    client = FakeClient(np.zeros((50, 54), dtype=np.float32), metadata)
    with pytest.raises(ValueError, match="server|metadata|contract|inference"):
        Pi05CarPolicy(_info(), client=client, config=_config())


def test_policy_rejects_the_current_19999_metadata_until_source_hz_is_declared():
    metadata = dict(SERVER_METADATA)
    metadata.pop("source_hz")
    client = FakeClient(np.zeros((50, 54), dtype=np.float32), metadata)

    with pytest.raises(ValueError, match="source_hz|contract"):
        Pi05CarPolicy(_info(), client=client, config=_config())


def test_policy_checks_configured_checkpoint_digests():
    client = FakeClient(np.zeros((50, 54), dtype=np.float32))
    with pytest.raises(ValueError, match="checkpoint_manifest_sha256"):
        Pi05CarPolicy(
            _info(),
            client=client,
            config=_config(checkpoint_manifest_sha256="c" * 64),
        )


@pytest.mark.parametrize("replan_interval", [0, 51, 2.5])
def test_config_rejects_an_invalid_replan_interval(replan_interval):
    with pytest.raises(ValueError, match="replan_interval"):
        _config(replan_interval=replan_interval)


@pytest.mark.parametrize(
    "field", ["checkpoint_manifest_sha256", "normalization_sha256"]
)
def test_config_requires_pinned_checkpoint_digests(field):
    with pytest.raises(ValueError, match=field):
        _config(**{field: "not-a-digest"})


def test_config_cannot_relax_the_pi05_80ms_source_skew_limit():
    with pytest.raises(ValueError, match="max_source_skew_s"):
        _config(max_source_skew_s=0.081)


def test_policy_rejects_source_timestamps_outside_the_pi05_skew_contract():
    policy = Pi05CarPolicy(
        _info(),
        client=FakeClient(np.zeros((50, 54), dtype=np.float32)),
        config=_config(),
    )
    observation = _observation()
    observation.image_times["cam0"] = observation.state_time - 0.081

    with pytest.raises(ValueError, match="timestamp|skew"):
        policy.act(observation)


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(np.zeros((49, 54), dtype=np.float32), id="short-horizon"),
        pytest.param(np.zeros((51, 54), dtype=np.float32), id="long-horizon"),
        pytest.param(np.zeros((50, 53), dtype=np.float32), id="wrong-dimension"),
        pytest.param(np.full((50, 54), np.nan, dtype=np.float32), id="non-finite"),
    ],
)
def test_policy_rejects_non_contract_model_actions(reply):
    policy = Pi05CarPolicy(_info(), client=FakeClient(reply), config=_config())
    with pytest.raises(ValueError, match="finite|50|54|action"):
        policy.act(_observation())


def test_inference_failure_is_recorded_and_never_falls_back_to_scripted_actions():
    class FailingClient(FakeClient):
        def infer(self, request):
            raise RuntimeError("inference unavailable")

    events = []
    policy = Pi05CarPolicy(
        _info(),
        client=FailingClient(np.zeros((50, 54), dtype=np.float32)),
        config=_config(),
        on_inference=events.append,
    )

    with pytest.raises(RuntimeError, match="inference unavailable"):
        policy.act(_observation())
    assert [event["status"] for event in events] == ["started", "failed"]
    assert events[-1]["error"]["type"] == "RuntimeError"

import json
from pathlib import Path

import numpy as np
import pytest

from single_franka.sharpa_model import Inputs, Outputs, build_config, read_contract


@pytest.fixture
def checkpoint(tmp_path):
    joints = [f"left_fr3_joint{i}" for i in range(1, 8)] + [
        f"hand_{i}" for i in range(22)
    ]
    names = [n + ".position" for n in joints[:7]] + [
        f"arm_velocity_{i}" for i in range(7)
    ]
    names += [n + ".position" for n in joints[7:]] + [
        f"hand_velocity_{i}" for i in range(22)
    ]
    manifest = json.loads(
        (
            Path(__file__).parents[1]
            / "single_franka/checkpoint_runtime/source_manifest.json"
        ).read_text()
    )
    runtime = dict(source_lock={}, task_lock={})
    for name, entry in manifest["files"].items():
        runtime["task_lock" if name == "action_supervision.py" else "source_lock"][
            entry["training_path"]
        ] = entry["source_sha256"]
    facts = dict(
        state_names=names,
        action_names=[
            n + (".position" if i < 7 else ".command") for i, n in enumerate(joints)
        ],
        raw_state_dim=58,
        action_dim=29,
        fps=30,
        prompts=["actual recorded task"],
    )
    plan = dict(
        module="company_tasks.pi05.cup_sharpa.baseline.cup_sharpa_fullft_v2",
        training_mode="fullft",
        config_name="test_sharpa",
        runtime=runtime,
        values=dict(
            action_semantics="delta",
            action_horizon=50,
            rtc_max_delay=10,
            asset_id="test_norm",
        ),
        vectors=dict(
            fps=30,
            state_indices={"58": list(range(7)) + list(range(14, 36))},
            action_indices=list(range(29)),
        ),
        config=dict(
            prompt_example="wrong example",
            dataset=dict(inspection=dict(facts=facts)),
            runtime=dict(
                task_spec=dict(
                    action_supervision=dict(delta_mask=[True] * 7 + [False] * 22),
                    source_protocol=dict(
                        baseline_metadata=dict(fullft=dict(joint_names=joints))
                    ),
                )
            ),
        ),
    )
    (tmp_path / "deployment_identity.json").write_text(
        json.dumps({"run_metadata": {"pi05-plan.json": plan}})
    )
    directory = tmp_path / "assets/test_norm"
    directory.mkdir(parents=True)
    stats = dict(mean=[0] * 29, std=[1] * 29, q01=[-1] * 29, q99=[1] * 29)
    (directory / "norm_stats.json").write_text(
        json.dumps({"norm_stats": dict(state=stats, actions=stats)})
    )
    return tmp_path


def test_contract_uses_recorded_prompt_and_arm_hand_joint_order(checkpoint):
    contract = read_contract(checkpoint)
    assert contract.prompt == "actual recorded task"
    assert len(contract.joint_names) == 29
    assert contract.state_indices == tuple(range(7)) + tuple(range(14, 36))
    config = build_config(contract)
    assert config.model.rtc_max_delay == 10 and config.model.action_dim == 32
    assert config.model.action_horizon == 50


def test_only_arm_actions_are_delta_and_inputs_are_not_mutated(checkpoint):
    from openpi import transforms

    contract = read_contract(checkpoint)
    state = np.arange(58, dtype=np.float32)
    actions = np.ones((50, 29), np.float32) * 100
    raw = {
        "observation/state": state,
        "actions": actions,
        "observation/image": np.ones((224, 224, 3), np.uint8),
        "observation/wrist_image": np.ones((224, 224, 3), np.uint8),
    }
    converted = Inputs(contract)(raw)
    np.testing.assert_array_equal(
        converted["state"], state[list(contract.state_indices)]
    )
    assert not converted["image_mask"]["right_wrist_0_rgb"]
    mask = (True,) * 7 + (False,) * 22
    delta = transforms.DeltaActions(mask)(converted)
    np.testing.assert_array_equal(delta["actions"][0, :7], 100 - state[:7])
    np.testing.assert_array_equal(delta["actions"][:, 7:], actions[:, 7:])
    np.testing.assert_array_equal(actions, np.full((50, 29), 100))
    absolute = transforms.AbsoluteActions(mask)(delta)
    np.testing.assert_array_equal(Outputs()(absolute)["actions"], actions)


def test_candidate_batch_rebase_matches_individual_physical_action_transforms(
    checkpoint,
):
    from openpi import transforms
    from openpi.shared.normalize import NormStats

    contract = read_contract(checkpoint)
    rng = np.random.default_rng(19)
    state = rng.normal(size=58).astype(np.float32)
    actions = rng.normal(size=(8, 50, 29)).astype(np.float32)
    stats = NormStats(
        mean=np.zeros(29),
        std=np.ones(29),
        q01=np.linspace(-2.0, -0.5, 29),
        q99=np.linspace(0.5, 2.0, 29),
    )
    convert = transforms.compose(
        [
            Inputs(contract),
            transforms.DeltaActions((True,) * 7 + (False,) * 22),
            transforms.Normalize(dict(state=stats, actions=stats), use_quantiles=True),
            transforms.PadStatesAndActions(32),
        ]
    )
    raw = {
        "observation/state": state,
        "observation/image": np.zeros((224, 224, 3), np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
    }
    batch = convert({**raw, "actions": actions})
    separate = [convert({**raw, "actions": action}) for action in actions]
    np.testing.assert_array_equal(
        batch["actions"], np.stack([x["actions"] for x in separate])
    )
    np.testing.assert_array_equal(batch["state"], separate[0]["state"])
    np.testing.assert_array_equal(
        batch["image"]["base_0_rgb"], raw["observation/image"]
    )


@pytest.mark.parametrize("shape", [7, 29, 57])
def test_old_or_ambiguous_state_contract_is_rejected(checkpoint, shape):
    with pytest.raises(ValueError, match="58D"):
        Inputs(read_contract(checkpoint))({"observation/state": np.zeros(shape)})


@pytest.mark.parametrize("field", ["fps", "delta_mask", "runtime", "norm"])
def test_incompatible_training_contract_is_rejected(checkpoint, field):
    path = checkpoint / "deployment_identity.json"
    doc = json.loads(path.read_text())
    plan = doc["run_metadata"]["pi05-plan.json"]
    if field == "fps":
        plan["vectors"]["fps"] = 20
    elif field == "delta_mask":
        plan["config"]["runtime"]["task_spec"]["action_supervision"]["delta_mask"][
            -1
        ] = True
    elif field == "runtime":
        plan["runtime"]["source_lock"]["src/openpi/models/pi0.py"] = "different"
    else:
        p = checkpoint / "assets/test_norm/norm_stats.json"
        norm = json.loads(p.read_text())
        norm["norm_stats"]["state"]["mean"].pop()
        p.write_text(json.dumps(norm))
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        read_contract(checkpoint)


def prefix_policy(checkpoint, monkeypatch):
    from types import SimpleNamespace

    import jax
    from openpi import transforms
    from single_franka import sharpa_prefix

    contract = read_contract(checkpoint)
    stats = transforms.NormStats(
        mean=np.zeros(29), std=np.ones(29), q01=-np.ones(29), q99=np.ones(29)
    )
    mask = (True,) * 7 + (False,) * 22
    captured = {}

    def sample(key, observation, *, prefix_actions, prefix_length, **kwargs):
        captured.update(
            prefix_actions=np.array(prefix_actions),
            prefix_length=prefix_length,
            state=np.array(observation.state),
        )
        output = np.array(prefix_actions)
        output[:, prefix_length:, :] += 0.025
        return output

    def compile(method, **kwargs):
        assert kwargs == dict(static_argnames=("prefix_length",))
        return method

    monkeypatch.setattr(sharpa_prefix.nnx_utils, "module_jit", compile)
    core = SimpleNamespace(
        _model=SimpleNamespace(
            action_horizon=50, action_dim=32, rtc_max_delay=10, sample_actions=sample
        ),
        _input_transform=transforms.compose(
            [
                Inputs(contract),
                transforms.DeltaActions(mask),
                transforms.Normalize(
                    dict(state=stats, actions=stats), use_quantiles=True
                ),
                transforms.PadStatesAndActions(32),
                lambda data: {k: v for k, v in data.items() if k != "prompt"},
            ]
        ),
        _output_transform=transforms.compose(
            [
                transforms.Unnormalize(
                    dict(state=stats, actions=stats), use_quantiles=True
                ),
                transforms.AbsoluteActions(mask),
                Outputs(),
            ]
        ),
        _sample_kwargs={},
        _rng=jax.random.key(0),
        metadata={},
    )
    return sharpa_prefix.SharpaPrefixPolicy(core), core, captured


def test_clean_prefix_is_normalized_against_current_state_before_sampling(
    checkpoint, monkeypatch
):
    policy, core, captured = prefix_policy(checkpoint, monkeypatch)
    state = np.arange(58, dtype=np.float32) * 0.01
    reference = np.full((50, 29), 0.3, np.float32)
    original = reference.copy()
    raw = {
        "observation/state": state,
        "observation/image": np.zeros((224, 224, 3), np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
        "prompt": "actual recorded task",
    }
    expected = core._input_transform({**raw, "actions": reference.copy()})["actions"]
    result = policy.infer(raw, prefix_actions=reference, prefix_length=8)
    np.testing.assert_allclose(captured["prefix_actions"][0], expected, atol=2e-8)
    np.testing.assert_allclose(expected[0, :7], reference[0, :7] - state[:7], atol=1e-6)
    np.testing.assert_allclose(expected[0, 7:29], reference[0, 7:], atol=1e-6)
    np.testing.assert_allclose(result["actions"][:8], reference[:8], atol=1e-6)
    assert np.all(result["actions"][8:] > reference[8:] + 0.02)
    np.testing.assert_array_equal(reference, original)
    assert "actions" not in raw
    assert result["rtc_prefix"]["prefix_length"] == 8


@pytest.mark.parametrize("length", [-1, 11, True, 2.0])
def test_prefix_length_stays_in_checkpoint_training_range(
    checkpoint, monkeypatch, length
):
    policy, _, _ = prefix_policy(checkpoint, monkeypatch)
    with pytest.raises(ValueError, match="prefix_length"):
        policy.infer({}, prefix_length=length)


@pytest.mark.parametrize(
    "reference", [None, np.zeros((50, 7)), np.full((50, 29), np.nan)]
)
def test_malformed_prefix_is_rejected_before_inference(
    checkpoint, monkeypatch, reference
):
    policy, _, captured = prefix_policy(checkpoint, monkeypatch)
    with pytest.raises(ValueError, match="prefix_actions"):
        policy.infer({}, prefix_actions=reference, prefix_length=8)
    assert not captured


def test_zero_prefix_reuses_ordinary_sampler(checkpoint, monkeypatch):
    policy, core, captured = prefix_policy(checkpoint, monkeypatch)
    calls = []
    core.infer = lambda observation, **kwargs: calls.append((observation, kwargs)) or {
        "actions": np.zeros((50, 29))
    }
    raw = {"test": 1}
    noise = np.zeros((50, 32))
    result = policy.infer(raw, noise=noise)
    assert result["actions"].shape == (50, 29) and not captured
    assert calls[0][0] == raw and calls[0][0] is not raw
    assert calls[0][1]["noise"] is noise


def test_prefix_service_echoes_the_committed_reference_identity():
    from types import SimpleNamespace
    from single_franka.sharpa_prefix import SharpaPrefixServerPolicy

    calls = []
    core = SimpleNamespace(
        infer=lambda observation, **kwargs: calls.append((observation, kwargs))
        or {"actions": np.zeros((50, 29))}
    )
    service = SharpaPrefixServerPolicy(core)
    reference = np.ones((50, 29))
    result = service.infer(
        {
            "test": 1,
            "rtc_prefix_context": dict(
                protocol=1,
                has_previous=True,
                source_state_time_s=100.0,
                source_inference_id="accepted",
                delay_steps=8,
                reference_actions=reference,
            ),
        }
    )
    assert calls[0][0] == {"test": 1}
    assert calls[0][1]["prefix_length"] == 8
    assert calls[0][1]["prefix_actions"] is reference
    assert result["rtc_prefix"]["source_inference_id"] == "accepted"
    assert result["rtc_prefix"]["conditioned"]
    with pytest.raises(ValueError, match="execution-reference"):
        service.infer({"test": 1})

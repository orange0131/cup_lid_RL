import os
from pathlib import Path

import numpy as np
import pytest
from openpi import transforms

from expo_ft.agents.vla.pi05 import Pi05Agent
from expo_ft.data.replay_buffer import PiReplayBuffer
from single_franka.model import get_config
from single_franka.rtc_model import identity
from single_franka.schema import observation


@pytest.fixture(scope="module")
def config():
    root = Path(
        os.environ.get("EXPO_SFT_CHECKPOINT", ".deploy/checkpoints/pi05_single_RTC")
    )
    values = identity(root)
    return get_config(
        assets_dir=str(root / "assets"),
        asset_id=values["asset_id"],
        rtc_checkpoint=True,
    )


def raw(state):
    image = np.full((224, 224, 3), 128, np.uint8)
    return observation(state, image, image)


def test_pinned_5999_contract_and_delta_training_inputs(config):
    assert config.model.rtc_max_delay == 10
    data = config.data.create(config.assets_dirs, config.model)
    q = np.arange(7, dtype=np.float32) * 0.1
    inputs = raw(q)
    inputs["actions"] = np.tile(q + 0.02, (50, 1))
    mapped = transforms.compose(data.data_transforms.inputs)(inputs)
    np.testing.assert_allclose(mapped["actions"], 0.02, atol=1e-6)


def test_output_uses_each_requests_measured_origin_not_zero_or_previous_request(config):
    actor = Pi05Agent.__new__(Pi05Agent)
    actor.train_config, actor.model_config, actor.action_dim = config, config.model, 7
    actor.data_config = config.data.create(config.assets_dirs, config.model)
    actor.output_transforms = actor._build_output_transform_pipeline()
    delta = np.full((2, 50, 7), 0.015, np.float32)
    normalized = transforms.Normalize(
        actor.data_config.norm_stats, use_quantiles=actor.data_config.use_quantile_norm
    )({"actions": delta})["actions"]
    for q in (np.arange(7) * 0.1, np.arange(7) * -0.2):
        result = actor.process_transformed_outputs(normalized, reference_state=q)
        np.testing.assert_allclose(
            result, np.broadcast_to(q + 0.015, result.shape), atol=2e-6
        )
    with pytest.raises(ValueError, match="originating"):
        actor.process_transformed_outputs(normalized)


def test_inference_preprocessing_accepts_delta_checkpoint_without_action_labels(config):
    actor = Pi05Agent.__new__(Pi05Agent)
    actor.train_config, actor.model_config = config, config.model
    actor.data_config = config.data.create(config.assets_dirs, config.model)
    actor.input_transforms, actor.input_model_transforms = actor._build_input_transform_pipeline()
    sample = raw(np.arange(7, dtype=np.float32) * 0.1)
    original = sample["observation/state"].copy()
    for _ in range(2):
        packed = actor.process_raw_inputs(sample, 7, 224)
        assert packed["state"].shape == (1, 32)
        assert packed["image"]["base_0_rgb"].shape == (1, 224, 224, 3)
        assert packed["tokenized_prompt"].shape == (1, 256)
        assert "actions" not in packed and "actions" not in sample
        np.testing.assert_array_equal(sample["observation/state"], original)


def test_replay_future_action_is_relative_to_each_earlier_observation(config):
    buffer = PiReplayBuffer(np.zeros((1, 7), np.float32), 4, config, replan_steps=2)
    q0, q1 = (
        np.arange(7, dtype=np.float32) * 0.1,
        np.arange(7, dtype=np.float32) * 0.1 + 0.04,
    )
    a0, a1 = q0 + 0.01, q1 + 0.02
    for q, action, done in ((q0, a0, False), (q1, a1, True)):
        buffer.insert(
            dict(
                observations=raw(q),
                actions=action,
                rewards=float(done),
                masks=float(not done),
                dones=done,
            )
        )
    norms = buffer._data_config.norm_stats
    unnormalize = transforms.Unnormalize(
        {"actions": norms["actions"]},
        use_quantiles=buffer._data_config.use_quantile_norm,
    )
    first = unnormalize({"actions": buffer.dataset_dict["actions"][0]})["actions"][
        :, :7
    ]
    second = unnormalize({"actions": buffer.dataset_dict["actions"][1]})["actions"][
        :, :7
    ]
    np.testing.assert_allclose(first[0], a0 - q0, atol=1e-6)
    np.testing.assert_allclose(first[1], a1 - q0, atol=1e-6)
    np.testing.assert_allclose(second[0], a1 - q1, atol=1e-6)
    saved = buffer.dataset_dict["actions"][1].copy()
    buffer.insert(
        dict(observations=raw(q0), actions=a0, rewards=0.0, masks=1.0, dones=False)
    )
    np.testing.assert_array_equal(buffer.dataset_dict["actions"][1], saved)


def test_wrong_normalization_is_rejected(config):
    with pytest.raises(ValueError, match="normalization"):
        get_config(
            assets_dir=config.data.assets.assets_dir,
            asset_id="cup_insert_v1_20hz_300ep",
            rtc_checkpoint=True,
        )


def test_configured_task_and_learner_use_the_same_5999_asset(config, monkeypatch):
    from configs.model.expo_single_franka_rtc import get_config as model_config
    from configs.task.single_franka_rtc import get_config as task_config

    monkeypatch.setenv(
        "EXPO_SFT_CHECKPOINT", str(Path(config.data.assets.assets_dir).parent)
    )
    task, learner = task_config(), model_config()
    assert task.local_rtc and task.control_contract.edited_horizon == 50
    assert task.control_contract.execution_steps == 8
    assert task.auto_reset_steps == task.control_contract.autonomous_episode_steps == 1200
    assert task.max_episode_steps == task.control_contract.assisted_episode_steps == 1200
    assert task.control_contract.training_action_semantics == "delta"
    assert learner.pi05_asset_id == config.data.assets.asset_id


def test_invalid_complete_episode_never_reaches_replay():
    from single_franka.rtc_rollout import validate_episode

    q = np.zeros(7)
    row = dict(
        observations=raw(q),
        next_observations=raw(q),
        actions=q,
        source_time=1.0,
        dones=True,
        masks=0.0,
        rewards=0.0,
    )
    validate_episode([row], False)
    with pytest.raises(ValueError):
        validate_episode([dict(row, actions=np.full(7, np.nan))], False)
    with pytest.raises(ValueError):
        validate_episode([row], True)


def test_online_training_waits_for_a_real_success_window(config):
    from expo_ft.data.batch_processor import BatchProcessor

    buffer = PiReplayBuffer(np.zeros((1, 7), np.float32), 16, config, replan_steps=8)
    processor = BatchProcessor(buffer, None, None, 8, 1, 0, True, False)
    assert processor.update_blocked_reason() == "replay_window"
    for i in range(10):
        buffer.insert(dict(observations=raw(np.zeros(7)), actions=np.zeros(7),
                           rewards=0.1 if i == 54 else 0.0,
                           masks=float(i != 54), dones=i == 54))
    assert processor.update_blocked_reason() == "success_episode"
    buffer.mark_episode_success(0, 10)
    assert processor.update_blocked_reason() is None


@pytest.mark.parametrize('assisted', [False, True])
def test_vla_eligibility_survives_real_transition_save_restore(config, tmp_path, assisted):
    from expo_ft.data.replay_buffer import save_replay_buffer_transition, restore_replay_buffer

    buffer = PiReplayBuffer(np.zeros((1, 7), np.float32), 64, config, replan_steps=8)
    obs = raw(np.zeros(7))
    for i in range(60):
        row = dict(observations=obs, actions=np.zeros(7), rewards=float(i == 59),
                   masks=float(i != 59), dones=i == 59, is_hil=assisted and i == 30,
                   episode_success=True, episode_human_assisted=assisted,
                   vla_eligible=not assisted)
        buffer.insert(row)
        save_replay_buffer_transition(tmp_path, row, step=i)
    buffer.mark_episode_success(0, 60)
    expected = [] if assisted else list(range(11))
    assert buffer.sampleable_indices(vla_only=True).tolist() == expected
    buffer.clear()
    restore_replay_buffer(tmp_path, buffer)
    buffer.restore_success_marks()
    assert buffer.dataset_dict['is_success'][:60].all()
    assert buffer.sampleable_indices(vla_only=True).tolist() == expected


def test_weighted_outcome_and_penalty_preserve_success_through_real_buffer(config):
    from single_franka.rtc_rollout import validate_episode
    from single_franka.motion_reward import MotionReward, apply_motion_reward
    from dataclasses import asdict
    settings = dict(version='cap_jev_v2', minimum_probability=0.3,
                    probability_weighted=True)
    provenance = dict(source='jev', label='success', reward_version='cap_jev_v2',
                      terminal_reward=0.5001, reward_probability=0.5001)
    rows = [dict(observations=raw(np.zeros(7)), next_observations=raw(np.zeros(7)),
                 actions=np.full(7, (i % 2) * 0.05), source_time=1+i/20,
                 rewards=0.5001 if i == 3 else 0.0, dones=i == 3, masks=float(i != 3),
                 episode_success=True,
                 action_metadata=dict(reward_provenance=provenance, control_source='policy',
                     action_source='submitted_trajectory_reference', reference_at_monotonic_s=1+i/20))
            for i in range(4)]
    validate_episode(rows, True, task_reward=settings)
    shaped, _ = apply_motion_reward(rows, asdict(MotionReward()))
    assert shaped[-1]['rewards'] < 0.5
    buffer = PiReplayBuffer(np.zeros((1, 7), np.float32), 8, config, replan_steps=2)
    for row in shaped:
        buffer.insert(row)
    buffer.restore_success_marks()
    assert buffer.dataset_dict['is_success'][:4].all()
    rows[-1]['rewards'] = 1.0
    with pytest.raises(ValueError, match='terminal reward'):
        validate_episode(rows, True, task_reward=settings)

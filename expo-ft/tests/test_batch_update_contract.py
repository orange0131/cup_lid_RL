from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest

import expo_ft.agents  # noqa: F401 -- Initialize registry before the legacy replay import cycle.
from expo_ft.data.batch_processor import BatchProcessor
from expo_ft.agents.alg.batch_utils import prepare_vla_supervision


def test_batch64_utd20_uses_one_1280_critic_draw_and_a_64_success_draw():
    calls = []

    def iterator(*, sample_args, data_sharding, queue_size):
        calls.append(("critic", sample_args["batch_size"], queue_size))
        return iter(
            [{"actions": np.zeros((sample_args["batch_size"], 50, 7), np.float32)}]
        )

    def sample(size, **kwargs):
        calls.append(("actor", size, kwargs))
        return {"actions": np.zeros((size, 50, 7), np.float32)}

    buffer = NS(
        get_iterator=iterator,
        _insert_index=0,
        sample_jax=sample,
        _convert_to_openpi_format=lambda batch: batch,
        apply_data_sharding=lambda batch, _: batch,
    )
    processor = BatchProcessor(
        buffer, None, None, 64, 20, 0, True, False, prefetch_batches=1
    )
    critic, actor, _ = processor.next_batch(jax.random.PRNGKey(0))
    assert critic["actions"].shape == (1280, 50, 7)
    assert actor["actions"].shape == (64, 50, 7)
    assert calls == [("critic", 1280, 1), ("actor", 64, {"success_only": True})]


def vla_batch(size, value):
    return dict(
        actions=np.full((size, 50, 32), value, np.float32),
        state=np.full((size, 32), value, np.float32),
        image={"base_0_rgb": np.full((size, 2, 2, 3), value, np.float32)},
        image_mask={"base_0_rgb": np.ones(size, bool)},
        tokenized_prompt=np.ones((size, 8), np.int32),
        tokenized_prompt_mask=np.ones((size, 8), bool),
    )


def mixed_processor(*, online_available=True):
    calls = []

    def iterator(**kwargs):
        calls.append(("critic", kwargs["sample_args"]["batch_size"]))
        return iter([{"actions": np.full((1280, 8, 7), 2, np.float32)}])

    def online_sample(size, **kwargs):
        calls.append(("online_success", size, kwargs))
        if not online_available:
            return None
        return {
            **vla_batch(size, 2),
            "rewards": np.zeros(size),
            "next_state": np.zeros((size, 32)),
        }

    def expert_sample(size):
        calls.append(("expert", size))
        return vla_batch(size, 9)

    buffer = NS(
        get_iterator=iterator,
        _insert_index=0,
        sample_jax=online_sample,
        _convert_to_openpi_format=lambda batch: batch,
        sampleable_indices=lambda **kwargs: np.arange(1 if online_available else 0),
        apply_data_sharding=lambda batch, _: batch,
    )
    processor = BatchProcessor(
        buffer,
        None,
        None,
        64,
        20,
        0,
        True,
        False,
        vla_expert_pool=NS(sample=expert_sample),
        vla_expert_batch_size=16,
    )
    return processor, calls


def test_experts_only_enter_vla_with_exact_16_48_counts():
    processor, calls = mixed_processor()
    critic, actor, _ = processor.next_batch(jax.random.PRNGKey(0))
    assert np.all(critic["actions"] == 2)
    assert critic["actions"].shape[0] == 1280
    assert np.count_nonzero(actor["state"][:, 0] == 9) == 16
    assert np.count_nonzero(actor["state"][:, 0] == 2) == 48
    assert "rewards" not in actor and "next_state" not in actor
    assert calls == [
        ("critic", 1280),
        ("online_success", 48, {"success_only": True}),
        ("expert", 16),
    ]
    prepared = prepare_vla_supervision(actor, 32, 7, 50)
    assert prepared["full_actions"].shape == (64, 350)
    assert "actions" not in prepared and "next_image" not in prepared


def test_no_expert_only_fallback_if_online_success_unavailable():
    processor, calls = mixed_processor(online_available=False)
    with pytest.raises(RuntimeError, match="no expert-only fallback"):
        processor.next_batch(jax.random.PRNGKey(0))
    assert not any(call[0] == "expert" for call in calls)


def test_expert_pool_does_not_unblock_online_success_gate():
    processor, _ = mixed_processor()
    processor.replay_buffer.sampleable_indices = lambda **kw: np.arange(
        0 if kw.get("success_only") else 10
    )
    assert processor.update_blocked_reason() == "success_episode"


@pytest.mark.parametrize("actor_available", [True, False])
@pytest.mark.parametrize("critic_loop", ["scan", "host"])
def test_production_update_routes_experts_to_vla_and_online_only_to_editor(tmp_path, actor_available, critic_loop):
    from flax import struct
    import jax.numpy as jnp
    from openpi.training import sharding
    from expo_ft.agents.alg.expo_ft import EXPOLearner

    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:1]).reshape(1, 1),
        (sharding.BATCH_AXIS, sharding.FSDP_AXIS),
    )

    @struct.dataclass
    class Probe:
        rng: object
        _infer_cache: object = None
        critic_update_loop: str = struct.field(pytree_node=False, default="scan")
        actor = NS(model_config=NS(action_dim=32))
        action_dim, state_dim, action_horizon, replan_steps = 7, 7, 50, 8
        actor_success_only, n_edit_samples = True, 1
        critic_camera_keys = ("base_0_rgb",)

        @property
        def data_sharding(self):
            return jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS)
            )

        def data_augmentation_fn(self, key, images):
            return images

        def update_critic(self, batch):
            return self, {"critic_target": jnp.mean(batch["actions"])}

        def update_actor(self, batch):
            assert "next_image" not in batch and "rewards" not in batch
            return self, {
                "expert_count": jnp.sum(batch["full_actions"][:, 0] == 9),
                "online_count": jnp.sum(batch["full_actions"][:, 0] == 2),
            }

        def update_edit_actor(self, batch):
            assert batch["actions"].shape == (64, 8 * 7)
            return self, {"entropy": jnp.mean(batch["actions"])}

        def update_temperature(self, entropy):
            return self, {"editor_target": entropy}

    for name in ("_update_jit", "_critic_stage_jit", "_prepare_critic_minibatches_jit", "_critic_minibatch_jit", "_vla_stage_jit", "_edit_stage_jit", "update"):
        setattr(Probe, name, getattr(EXPOLearner, name))
    processor, _ = mixed_processor()
    _, actor_batch, _ = processor.next_batch(jax.random.PRNGKey(0))
    if not actor_available:
        actor_batch = None
    critic = vla_batch(1280, 2)
    critic.update(next_image=critic["image"], next_state=critic["state"])
    probe = Probe(jax.random.PRNGKey(0), critic_update_loop=critic_loop)
    _, info = EXPOLearner._update_jit.__wrapped__(probe, probe, critic, 20, actor_batch)
    from expo_ft.utils.learner_timing import LearnerTiming
    staged, staged_info = probe.update(
        probe, critic, 20, actor_batch, cache_infer=False,
        timing=LearnerTiming(tmp_path / "staged.jsonl"), update_index=1,
    )
    standard, standard_info = probe._update_jit(probe, critic, 20, actor_batch)
    np.testing.assert_array_equal(staged.rng, standard.rng)
    for key in standard_info:
        np.testing.assert_array_equal(staged_info[key], standard_info[key])
    if actor_available:
        assert int(info["expert_count"]) == 16
        assert int(info["online_count"]) == 48
        assert int(info["vla_updated"]) == 1
    else:
        assert "expert_count" not in info and int(info["vla_updated"]) == 0
    assert float(info["critic_target"]) == 2
    assert float(info["editor_target"]) == 2


@pytest.mark.parametrize(
    "override",
    [
        dict(offline_ratio=0.25),
        dict(actor_success_only=False),
        dict(use_dagger_hil_sampling=True),
        dict(dataset=[{}]),
    ],
)
def test_expert_pool_rejects_rl_or_hil_mixing(override):
    settings = dict(
        replay_buffer=None,
        offline_replay_buffer=None,
        data_sharding=None,
        batch_size=64,
        utd_ratio=20,
        offline_ratio=0,
        actor_success_only=True,
        use_dagger_hil_sampling=False,
        vla_expert_pool=NS(),
        vla_expert_batch_size=16,
    )
    settings.update(override)
    with pytest.raises(ValueError, match="online-only RL"):
        BatchProcessor(**settings)

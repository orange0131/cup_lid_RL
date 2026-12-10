from functools import partial

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from expo_ft.agents.alg.expo_ft import EXPOLearner
from expo_ft.utils.learner_timing import LearnerTiming


@struct.dataclass
class Mini:
    value: object
    rng: object
    count: object
    vla_count: object
    editor_count: object
    _infer_cache: object = None
    critic_update_loop: str = struct.field(pytree_node=False, default="host")

    update = EXPOLearner.update

    @partial(jax.jit, static_argnums=(3,))
    def _prepare_critic_minibatches_jit(self, agent, batch, utd):
        rng, key = jax.random.split(agent.rng)
        return agent.replace(rng=rng), {
            "x": batch["x"].reshape(utd, -1),
            "y": batch["y"].reshape(utd, -1),
        }

    @jax.jit
    def _critic_minibatch_jit(self, batch):
        rng, key = jax.random.split(self.rng)
        gradient = 2 * jnp.mean((self.value * batch["x"] - batch["y"]) * batch["x"])
        return self.replace(
            value=self.value - 0.01 * gradient, rng=rng, count=self.count + 1
        ), {"last_gradient": gradient}

    @jax.jit
    def _vla_stage_jit(self, agent, last, actor_batch):
        return agent.replace(
            vla_count=agent.vla_count + int(actor_batch is not None)
        ), {"vla_updated": int(actor_batch is not None)}

    @jax.jit
    def _edit_stage_jit(self, agent, last):
        return agent.replace(editor_count=agent.editor_count + 1), {}


@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("actor_batch", [None, {}])
def test_host_utd_preserves_minibatch_order_rng_and_single_vla_editor_updates(
    tmp_path, timed, actor_batch
):
    initial = Mini(
        jnp.array(0.5), jax.random.key(4), jnp.array(0), jnp.array(0), jnp.array(0)
    )
    batch = dict(x=jnp.linspace(0.1, 1.0, 80), y=jnp.linspace(1.0, 2.0, 80))
    _, minibatches = initial._prepare_critic_minibatches_jit(initial, batch, 20)
    expected = float(initial.value)
    rng, _ = jax.random.split(initial.rng)
    for x, y in zip(
        np.asarray(minibatches["x"]), np.asarray(minibatches["y"]), strict=True
    ):
        expected -= 0.01 * float(np.mean(2 * (expected * x - y) * x))
        rng, _ = jax.random.split(rng)
    timing = LearnerTiming(tmp_path / "timing.jsonl") if timed else None
    result, metrics = initial.update(
        initial,
        batch,
        20,
        actor_batch,
        cache_infer=False,
        timing=timing,
        update_index=1,
    )
    np.testing.assert_allclose(result.value, expected, rtol=1e-6)
    np.testing.assert_array_equal(
        jax.random.key_data(result.rng), jax.random.key_data(rng)
    )
    assert int(result.count) == 20
    assert int(result.vla_count) == int(actor_batch is not None)
    assert int(result.editor_count) == 1
    assert int(metrics["vla_updated"]) == int(actor_batch is not None)

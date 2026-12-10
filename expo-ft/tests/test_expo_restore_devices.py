from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
from flax import struct
from flax.training.train_state import TrainState

from expo_ft.agents.alg.expo_ft import (
    _check_training_devices,
    restore_checkpoint,
    save_checkpoint,
)


@struct.dataclass
class ActorState:
    params: object
    ema_params: object
    step: object


@struct.dataclass
class LearnerState:
    rng: object
    batch_encoder: object
    edit_actor: object
    temp: object
    critic: object
    target_critic: object
    actor_train_state: object
    target_actor_params: object
    data_sharding: object = struct.field(pytree_node=False)


def state(value, sharding):
    params = {"kernel": jax.device_put(np.full((8, 4), value, np.float32), sharding)}
    result = TrainState.create(apply_fn=lambda *args: None, params=params, tx=optax.adam(.01))
    return jax.tree.map(lambda x: jax.device_put(x, sharding) if getattr(x, "ndim", 0) == 2 else x, result)


@pytest.fixture
def placements():
    if len(jax.devices()) < 5:
        pytest.skip("requires five devices; CPU: XLA_FLAGS=--xla_force_host_platform_device_count=5")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[1:5]), ("fsdp",))
    return SimpleNamespace(
        update=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
        fsdp=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp")),
        sample=jax.sharding.SingleDeviceSharding(jax.devices()[0]),
    )


def learner(p, value, *, ema, default_target):
    critic = state(value, p.fsdp)
    actor = ActorState(
        params=critic.params,
        ema_params={"kernel": critic.params["kernel"] + 3} if ema else None,
        step=17,
    )
    return LearnerState(
        rng=jax.device_put(jax.random.PRNGKey(19), p.update),
        batch_encoder=critic, edit_actor=critic, temp=critic, critic=critic,
        target_critic=state(value + 2, p.sample if default_target else p.update),
        actor_train_state=actor, target_actor_params=critic.params,
        data_sharding=p.update,
    )


@pytest.mark.parametrize("ema", [False, True])
def test_restore_keeps_values_and_fsdp_but_moves_default_device_target(tmp_path, placements, ema):
    p = placements
    saved = learner(p, 5, ema=ema, default_target=False)
    template = learner(p, 0, ema=ema, default_target=True)
    with pytest.raises(ValueError, match="target_critic"):
        _check_training_devices(template)
    manager = ocp.CheckpointManager(
        tmp_path / "checkpoint",
        item_handlers={"agent": ocp.PyTreeCheckpointHandler(), "params": ocp.PyTreeCheckpointHandler()},
    )
    try:
        save_checkpoint(manager, saved, 17)
        manager.wait_until_finished()
        restored = restore_checkpoint(manager, template, 17)
        _check_training_devices(restored)
        for before, after in zip(jax.tree.leaves(saved), jax.tree.leaves(restored), strict=True):
            np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
        assert restored.critic.params["kernel"].sharding.is_equivalent_to(p.fsdp, 2)
        assert restored.target_actor_params["kernel"].sharding.is_equivalent_to(p.fsdp, 2)
        assert restored.target_critic.params["kernel"].devices() == p.update.device_set

        @jax.jit
        def update_probe(agent):
            return jnp.sum(agent.target_critic.params["kernel"]) + agent.rng[1]

        assert float(update_probe(restored)) == pytest.approx(7 * 32 + 19)
    finally:
        manager.close()

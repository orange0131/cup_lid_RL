from functools import partial
import pytest

import jax
import jax.numpy as jnp
import numpy as np

from expo_ft.distributions.tanh_normal import Normal
from expo_ft.networks import MLP
from single_franka.distributed_policy import network_definitions, select_candidates


def settings():
    return dict(
        hidden_dims=[16, 16],
        encoder_stage_sizes=[1, 1, 1, 1],
        encoder_num_filters=4,
        latent_dim_image=16,
        latent_dim_state=8,
        include_state=True,
        actor_drop=0.0,
        critic_layer_norm=True,
        num_qs=4,
        num_min_qs=2,
        N=8,
        n_edit_samples=8,
        edit_scale=0.02,
    )


@pytest.mark.parametrize("dim,prefix", [(7, 0), (29, 0), (29, 10)])
def test_local_network_parameter_schema_matches_existing_modules(dim, prefix):
    s = {**settings(), "action_dim": dim, "replan_steps": 8}
    encoder, editor, critic = network_definitions(s)
    keys = jax.random.split(jax.random.key(0), 3)
    obs = jnp.zeros((1, 32, 32, 6))
    encoded = jnp.zeros((1, 16))
    actions = jnp.zeros((1, 8 * dim))
    state = jnp.zeros((1, 32))
    enc_params = encoder.init(keys[0], obs)["params"]
    edit_params = editor.init(keys[1], encoded, actions=actions, p=state)["params"]
    q_params = critic.init(keys[2], encoded, actions, p=state)["params"]
    assert enc_params and edit_params and q_params
    candidates = jnp.zeros((8, 50, 32))
    result, qs, index = jax.jit(
        partial(select_candidates, (encoder, editor, critic), s)
    )(
        dict(encoder=enc_params, editor=edit_params, critic=q_params),
        obs,
        state,
        candidates,
        keys[0],
        edit_start=prefix,
    )
    assert result.shape == (50, 32) and qs.shape == (16,)
    assert 0 <= index < 16 and np.isfinite(result).all()
    # Editing and scoring leave the returned VLA tail intact.
    np.testing.assert_array_equal(result[:prefix], 0)
    np.testing.assert_array_equal(result[prefix + 8 :], 0)


def test_gaussian_parameter_head_preserves_training_parameter_names():
    base = partial(MLP, hidden_dims=(8,), activate_final=True)
    model = Normal(base, 56, return_parameters=True)
    inputs = jnp.ones((2, 32))
    params = model.init(jax.random.key(0), inputs)
    mean, log_std = model.apply(params, inputs)
    assert mean.shape == log_std.shape == (2, 56)
    assert {"OutputDenseMean", "OutputDenseLogStd"}.issubset(params["params"])
    np.testing.assert_array_less(log_std, 2.001)


def test_training_distribution_and_local_gaussian_head_match():
    import pytest

    pytest.importorskip("tensorflow_probability.substrates.jax")
    base = partial(MLP, hidden_dims=(8,), activate_final=True)
    inputs = jnp.ones((2, 32))
    local = Normal(base, 56, return_parameters=True)
    params = local.init(jax.random.key(0), inputs)
    means, logs = local.apply(params, inputs)
    training = Normal(base, 56).apply(params, inputs)
    np.testing.assert_allclose(training.mean(), means, rtol=1e-6)
    np.testing.assert_allclose(training.stddev(), np.exp(logs), rtol=1e-6)

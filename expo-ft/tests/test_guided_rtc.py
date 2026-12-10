from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from single_franka.guided_rtc import GuidedPolicy, guided_velocity, soft_mask


def test_original_soft_mask_has_full_prefix_decay_and_free_tail():
    w = np.asarray(soft_mask(50, 4, 42))
    np.testing.assert_array_equal(w[:4], 1)
    assert np.all(np.diff(w[4:42]) < 0)
    np.testing.assert_array_equal(w[42:], 0)
    c = (42 - 4) / (42 - 4 + 1)
    assert w[4] == pytest.approx(c * np.expm1(c) / np.expm1(1))


def test_vjp_uses_full_denoiser_jacobian_and_reverse_time_sign():
    x, target, weights, t = (
        jnp.array([1.0, 2.0]),
        jnp.array([3.0, 4.0]),
        jnp.array([1.0, 0.2]),
        0.6,
    )
    matrix = jnp.array([[0.1, 0.4], [0.3, -0.2]])
    velocity = lambda value: matrix @ value
    denoiser_jacobian = np.eye(2) - t * np.array(matrix)
    error = (target - (x - t * velocity(x))) * weights
    r2 = t**2 / (t**2 + (1 - t) ** 2)
    strength = min(5, t / ((1 - t) * r2))
    expected = velocity(x) - strength * denoiser_jacobian.T @ error
    np.testing.assert_allclose(
        guided_velocity(velocity, x, t, target, weights, 5), expected, rtol=1e-6
    )
    np.testing.assert_allclose(
        guided_velocity(velocity, x, t, target, weights * 0, 5), velocity(x)
    )


def test_rtc_reference_uses_input_transform_and_only_seven_physical_dimensions(
    monkeypatch,
):
    monkeypatch.setattr("single_franka.guided_rtc.nnx_utils.module_jit", lambda fn: fn)
    captured = {}
    state = np.arange(7, dtype=np.float32)
    reference = np.tile(state + 0.02, (50, 1))

    def transform(raw):
        raw["actions"] -= raw["observation/state"]
        actions = raw["actions"] * 10
        return dict(
            state=np.zeros(32),
            image={},
            image_mask={},
            actions=np.pad(actions, ((0, 0), (0, 25))),
        )

    def sample(key, observation, **kwargs):
        captured.update(kwargs)
        return jnp.zeros((1, 50, 32))

    core = NS(
        _model=NS(action_horizon=50, action_dim=32, sample_actions=sample),
        _rng=jax.random.key(0),
        _input_transform=transform,
        _output_transform=lambda x: x,
    )
    policy = GuidedPolicy(core)
    context = dict(
        protocol=1,
        has_previous=True,
        reference_actions=reference,
        delay_steps=4,
        overlap_steps=42,
        source_inference_id="old",
    )
    policy.infer({"observation/state": state}, rtc_context=context)
    np.testing.assert_allclose(captured["rtc_actions"][0, :, :7], 0.2, atol=2e-6)
    np.testing.assert_array_equal(captured["rtc_weights"][0, :, 7:], 0)
    np.testing.assert_array_equal(reference, np.tile(state + 0.02, (50, 1)))
    np.testing.assert_array_equal(policy.last_info["reference_actions"], reference)
    assert policy.last_info["guided"]


@pytest.mark.parametrize(
    "context",
    [
        dict(protocol=2),
        dict(
            protocol=1,
            has_previous=True,
            reference_actions=np.zeros((50, 7)),
            delay_steps=43,
            overlap_steps=42,
        ),
    ],
)
def test_invalid_context_is_rejected(monkeypatch, context):
    monkeypatch.setattr("single_franka.guided_rtc.nnx_utils.module_jit", lambda fn: fn)
    policy = GuidedPolicy(
        NS(_model=NS(action_horizon=50, action_dim=32, sample_actions=lambda: None))
    )
    with pytest.raises(ValueError):
        policy.infer({}, rtc_context=context)

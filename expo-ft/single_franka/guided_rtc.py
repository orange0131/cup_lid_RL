"""Original inference-time RTC guidance, using the paper's VJP and soft mask."""

import dataclasses
import types

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as model_api
from openpi.shared import nnx_utils
from single_franka.checkpoint_runtime.pi0 import Pi0, make_attn_mask
from single_franka.checkpoint_runtime.pi0_config import Pi0Config


def soft_mask(horizon, delay, overlap):
    i = jnp.arange(horizon)
    c = jnp.clip((overlap - i) / jnp.maximum(overlap - delay + 1, 1), 0, 1)
    return jnp.where(
        i < delay, 1.0, jnp.where(i < overlap, c * jnp.expm1(c) / jnp.expm1(1.0), 0.0)
    )


def guided_velocity(velocity_fn, x, time, target, weights, beta):
    # The pinned model runs t=1 -> 0, the reverse of the paper's tau.
    def denoise(value):
        v = velocity_fn(value)
        return value - time * v, v

    estimate, pullback, velocity = jax.vjp(denoise, x, has_aux=True)
    error = (target - estimate) * weights
    correction = pullback(error)[0]
    r2 = time**2 / (time**2 + (1 - time) ** 2)
    strength = jnp.minimum(beta, time / jnp.maximum((1 - time) * r2, 1e-6))
    return velocity - strength * correction


class GuidedPi0(Pi0):
    def sample_actions(
        self,
        rng,
        observation,
        *,
        rtc_actions,
        rtc_weights,
        num_steps=10,
        noise=None,
        guidance_beta=5.0,
    ):
        observation = model_api.preprocess_observation(None, observation, train=False)
        batch = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(
                rng, (batch, self.action_horizon, self.action_dim)
            )
        tokens, mask, ar = self.embed_prefix(observation)
        _, cache = self.PaliGemma.llm(
            [tokens, None],
            mask=make_attn_mask(mask, ar),
            positions=jnp.cumsum(mask, axis=1) - 1,
        )

        def step(carry):
            x, t = carry

            def velocity(value):
                suffix, suffix_mask, suffix_ar, cond = self.embed_suffix(
                    observation,
                    value,
                    jnp.broadcast_to(t, batch),
                )
                attention = jnp.concatenate(
                    [
                        einops.repeat(mask, "b p -> b s p", s=suffix.shape[1]),
                        make_attn_mask(suffix_mask, suffix_ar),
                    ],
                    axis=-1,
                )
                positions = (
                    jnp.sum(mask, axis=-1)[:, None]
                    + jnp.cumsum(suffix_mask, axis=-1)
                    - 1
                )
                (_, result), _ = self.PaliGemma.llm(
                    [None, suffix],
                    mask=attention,
                    positions=positions,
                    kv_cache=cache,
                    adarms_cond=[None, cond],
                )
                return self.action_out_proj(result[:, -self.action_horizon :])

            delta = jax.lax.cond(
                jnp.any(rtc_weights > 0),
                lambda _: (
                    -guided_velocity(
                        velocity, x, t, rtc_actions, rtc_weights, guidance_beta
                    )
                    / num_steps
                ).astype(x.dtype),
                lambda _: (-1.0 / num_steps * velocity(x)).astype(x.dtype),
                operand=None,
            )
            return x + delta, t - 1.0 / num_steps

        result, _ = jax.lax.while_loop(
            lambda c: c[1] >= 0.5 / num_steps, step, (noise, 1.0)
        )
        return result


@dataclasses.dataclass(frozen=True)
class GuidedConfig(Pi0Config):
    def create(self, rng):
        return GuidedPi0(self, rngs=nnx.Rngs(rng))


class GuidedPolicy:
    def __init__(self, policy, *, beta=5.0):
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("positive finite RTC guidance beta required")
        self.policy, self.beta = policy, beta
        self.sample = nnx_utils.module_jit(policy._model.sample_actions)
        self.last_info = None

    def infer(self, observation, *, rtc_context=None):
        horizon, dim = self.policy._model.action_horizon, self.policy._model.action_dim
        raw = dict(observation)
        weights = np.zeros((horizon, dim), np.float32)
        info = dict(
            protocol=1,
            algorithm="original_rtc_vjp_soft_mask",
            guided=False,
            delay_steps=0,
            overlap_steps=0,
        )
        if rtc_context is not None:
            if rtc_context.get("protocol") != 1:
                raise ValueError("unsupported RTC guidance context")
            if rtc_context.get("has_previous"):
                reference = np.asarray(rtc_context["reference_actions"], np.float32)
                delay, overlap = (
                    int(rtc_context["delay_steps"]),
                    int(rtc_context["overlap_steps"]),
                )
                if (
                    reference.shape != (horizon, 7)
                    or not np.isfinite(reference).all()
                    or not 0 < delay <= overlap <= horizon
                ):
                    raise ValueError("invalid time-aligned RTC reference")
                raw["actions"] = reference.copy()
                temporal = np.asarray(soft_mask(horizon, delay, overlap))
                weights[:, :7] = temporal[:, None]
                info.update(
                    guided=True,
                    delay_steps=delay,
                    overlap_steps=overlap,
                    reference_actions=reference,
                    temporal_weights=temporal,
                    source_inference_id=rtc_context["source_inference_id"],
                )
        inputs = self.policy._input_transform(raw)
        target = np.asarray(inputs.pop("actions", np.zeros((horizon, dim), np.float32)))
        if target.shape != (horizon, dim) or not np.isfinite(target).all():
            raise ValueError(
                "RTC input transform must produce finite normalized H x action_dim labels"
            )
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)
        self.policy._rng, key = jax.random.split(self.policy._rng)
        actions = self.sample(
            key,
            model_api.Observation.from_dict(inputs),
            rtc_actions=jnp.asarray(target)[None],
            rtc_weights=jnp.asarray(weights)[None],
            guidance_beta=self.beta,
        )
        output = self.policy._output_transform(
            dict(
                state=np.asarray(inputs["state"][0]),
                actions=np.asarray(actions[0]),
            )
        )
        self.last_info = info
        return output


def validate_guidance(policy, observation):
    """Compare the pinned baseline and guidance on identical observations and noise."""
    core = policy.policy
    original_key = core._rng
    baseline = nnx_utils.module_jit(types.MethodType(Pi0.sample_actions, core._model))
    inputs = core._input_transform(dict(observation))
    batched = jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)
    normalized = baseline(
        jax.random.split(original_key)[1], model_api.Observation.from_dict(batched)
    )
    expected = core._output_transform(
        dict(state=np.asarray(batched["state"][0]), actions=np.asarray(normalized[0]))
    )["actions"]
    plain = policy.infer(observation)["actions"]
    difference = float(np.max(np.abs(plain - expected)))
    if difference > 1e-5:
        raise AssertionError(
            f"zero-mask RTC differs from pinned baseline: {difference}"
        )
    trials, arrays = [], {}
    for seed in (13, 37, 71):
        core._rng = jax.random.key(seed)
        reference = policy.infer(observation)["actions"]
        offset = {13: 0.01, 37: 0.03, 71: 0.06}[seed]
        reference = reference.copy()
        reference[:, 1] += offset
        reference[:, 3] -= offset / 2
        core._rng = original_key
        context = dict(
            protocol=1,
            has_previous=True,
            reference_actions=reference,
            delay_steps=8,
            overlap_steps=42,
            source_inference_id=f"offline_seed_{seed}",
        )
        guided = policy.infer(observation, rtc_context=context)["actions"]
        weights = np.asarray(soft_mask(50, 8, 42))[:, None]
        before = float(np.sum(weights * (plain - reference) ** 2) / (weights.sum() * 7))
        after = float(np.sum(weights * (guided - reference) ** 2) / (weights.sum() * 7))
        if not np.isfinite(guided).all() or after >= before:
            raise AssertionError(
                f"RTC failed to reduce weighted overlap error: {before} -> {after}"
            )
        trials.append(
            dict(
                seed=seed,
                synthetic_joint2_offset_rad=offset,
                baseline_weighted_mse_rad2=before,
                guided_weighted_mse_rad2=after,
                reduction_fraction=1 - after / before,
            )
        )
        arrays[f"reference_{seed}"] = reference
        arrays[f"guided_{seed}"] = guided
    core._rng = original_key
    arrays["baseline"] = plain
    return dict(
        status="passed", same_noise_baseline_max_abs_error_rad=difference, trials=trials
    ), arrays

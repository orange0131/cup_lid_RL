"""Training-matched clean-prefix sampling for the 29D Sharpa checkpoint."""

import time

import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as model_api
from openpi.shared import nnx_utils


class SharpaPrefixPolicy:
    def __init__(self, policy):
        model = policy._model
        if (model.action_horizon, model.action_dim, model.rtc_max_delay) != (
            50,
            32,
            10,
        ):
            raise ValueError(
                "Sharpa prefix inference requires the pinned H50/32D/RTC10 model"
            )
        self.policy = policy
        self.sample = nnx_utils.module_jit(
            model.sample_actions, static_argnames=("prefix_length",)
        )

    def infer(self, observation, *, prefix_actions=None, prefix_length=0, noise=None):
        if type(prefix_length) is not int or not 0 <= prefix_length <= 10:
            raise ValueError("prefix_length must be an integer in [0, 10]")
        if not prefix_length:
            return self.policy.infer(dict(observation), noise=noise)
        reference = np.asarray(prefix_actions, dtype=np.float32)
        if reference.shape != (50, 29) or not np.isfinite(reference).all():
            raise ValueError(
                "prefix_actions must be finite H50 x 29 absolute joint radians"
            )
        if "actions" in observation:
            raise ValueError(
                "prefix actions must be supplied separately from the observation"
            )
        raw = {**observation, "actions": reference.copy()}
        inputs = self.policy._input_transform(raw)
        normalized = np.asarray(inputs.pop("actions"))
        if normalized.shape != (50, 32) or not np.isfinite(normalized).all():
            raise ValueError(
                "prefix transform must produce finite H50 x 32 normalized actions"
            )
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)
        kwargs = dict(self.policy._sample_kwargs)
        if noise is not None:
            noise = np.asarray(noise)
            if noise.shape != (50, 32) or not np.isfinite(noise).all():
                raise ValueError("noise must be finite H50 x 32")
            kwargs["noise"] = jnp.asarray(noise)[None]
        self.policy._rng, key = jax.random.split(self.policy._rng)
        started = time.monotonic()
        actions = self.sample(
            key,
            model_api.Observation.from_dict(inputs),
            prefix_actions=jnp.asarray(normalized)[None],
            prefix_length=prefix_length,
            **kwargs,
        )
        actions = np.asarray(actions[0])
        output = self.policy._output_transform(
            dict(state=np.asarray(inputs["state"][0]), actions=actions)
        )
        result = np.asarray(output["actions"])
        if result.shape != (50, 29) or not np.isfinite(result).all():
            raise ValueError(
                "Sharpa prefix inference must return finite H50 x 29 actions"
            )
        error = float(np.max(abs(result[:prefix_length] - reference[:prefix_length])))
        if error > 1e-4:
            raise RuntimeError(
                f"generated prefix differs from committed reference: {error:g} rad"
            )
        output["policy_timing"] = dict(infer_ms=1000 * (time.monotonic() - started))
        output["rtc_prefix"] = dict(
            algorithm="trained_clean_prefix",
            prefix_length=prefix_length,
            max_prefix_error_rad=error,
        )
        return output

    @property
    def metadata(self):
        return self.policy.metadata

    def reset(self):
        reset = getattr(self.policy, "reset", None)
        if reset is not None:
            reset()


class SharpaPrefixServerPolicy:
    def __init__(self, policy):
        self.policy = policy

    def infer(self, observation):
        raw = dict(observation)
        context = raw.pop("rtc_prefix_context", None)
        if not isinstance(context, dict) or context.get("protocol") != 1:
            raise ValueError(
                "RTC prefix service requires execution-reference context protocol 1"
            )
        previous = context.get("has_previous")
        if type(previous) is not bool:
            raise ValueError("RTC prefix context must declare has_previous")
        stamp = context.get("source_state_time_s")
        if not isinstance(stamp, (int, float)) or not np.isfinite(stamp):
            raise ValueError("RTC prefix context requires a finite source timestamp")
        length, reference = 0, None
        if previous:
            length = context.get("delay_steps")
            if type(length) is not int or not 0 < length <= 10:
                raise ValueError(
                    "committed prefix exceeds the trained 1..10-step range"
                )
            if (
                not isinstance(context.get("source_inference_id"), str)
                or not context["source_inference_id"]
            ):
                raise ValueError(
                    "RTC prefix context requires the committed inference identity"
                )
            reference = context.get("reference_actions")
        result = self.policy.infer(raw, prefix_actions=reference, prefix_length=length)
        result["rtc_prefix"] = {
            **result.get("rtc_prefix", {}),
            "protocol": 1,
            "algorithm": "trained_clean_prefix",
            "conditioned": previous,
            "prefix_length": length,
            "source_state_time_s": stamp,
            "source_inference_id": context.get("source_inference_id")
            if previous
            else None,
        }
        return result

    @property
    def metadata(self):
        return self.policy.metadata

    def reset(self):
        self.policy.reset()

"""Single-GPU EXPO inference with explicit dynamic policy parameters and RTC."""

import dataclasses
from functools import partial
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as model_api
from openpi import transforms
from openpi.training import checkpoints
from single_franka.guided_rtc import GuidedConfig, soft_mask
from single_franka.model import get_config
from single_franka.policy_transfer import flatten, unflatten
from single_franka.rtc_model import identity


def network_definitions(settings):
    from expo_ft.distributions.tanh_normal import TanhNormal
    from expo_ft.networks import (
        MLP,
        MLPResNetV2,
        Ensemble,
        StateActionValue,
        PixelMultiplexer,
        PixelEditMultiplexer,
        BatchEncoder,
    )
    from expo_ft.networks.encoders import ResNetV2Encoder

    s = settings
    hidden = tuple(s["hidden_dims"])
    encoder = BatchEncoder(
        encoder_cls=partial(
            ResNetV2Encoder,
            stage_sizes=tuple(s["encoder_stage_sizes"]),
            num_filters=s["encoder_num_filters"],
        ),
        latent_dim=s["latent_dim_image"],
    )
    edit = PixelEditMultiplexer(
        network_cls=TanhNormal(
            partial(
                MLP,
                hidden_dims=hidden,
                dropout_rate=s.get("actor_drop"),
                activate_final=True,
                use_pnorm=s.get("use_pnorm", False),
            ),
            s.get("action_dim", 7) * s.get("replan_steps", 8),
            return_parameters=True,
        ),
        latent_dim=s["latent_dim_state"],
        include_state=s["include_state"],
    )
    base = (
        partial(MLPResNetV2, num_blocks=1)
        if s.get("use_critic_resnet", False)
        else partial(
            MLP,
            hidden_dims=hidden,
            activate_final=True,
            dropout_rate=s.get("critic_dropout_rate"),
            use_layer_norm=s["critic_layer_norm"],
            use_pnorm=s.get("use_pnorm", False),
        )
    )
    critic = PixelMultiplexer(
        network_cls=partial(
            Ensemble, net_cls=partial(StateActionValue, base_cls=base), num=s["num_qs"]
        ),
        latent_dim=s["latent_dim_state"],
        include_state=s["include_state"],
    )
    return encoder, edit, critic


def select_candidates(
    definitions, settings, params, images, states, candidates, rng, edit_start=0
):
    from expo_ft.networks import subsample_image_ensemble

    encoder, editor, critic = definitions
    n, edited = settings["N"], settings["n_edit_samples"]
    encoded = encoder.apply({"params": params["encoder"]}, images, stop_gradient=True)
    dim, count = settings.get("action_dim", 7), settings.get("replan_steps", 8)
    window = jax.lax.dynamic_slice_in_dim(candidates, edit_start, count, axis=1)
    base = window[:, :, :dim].reshape(n, count * dim)
    observations = jnp.repeat(encoded, edited, axis=0)
    state = jnp.repeat(states, edited, axis=0)
    means, log_stds = editor.apply(
        {"params": params["editor"]}, observations, actions=base[:edited], p=state
    )
    key, qkey = jax.random.split(rng)
    edits = (
        jnp.tanh(means + jnp.exp(log_stds) * jax.random.normal(key, means.shape))
        * settings["edit_scale"]
    )
    if settings.get("edit_action_xyzg", False):
        edits *= jnp.tile(jnp.array([1, 1, 1, 0, 0, 0, 1]), 8)
    modified = window[:edited].at[:, :, :dim].add(edits.reshape(edited, count, dim))
    changed = jax.lax.dynamic_update_slice_in_dim(
        candidates[:edited], modified, edit_start, axis=1
    )
    all_candidates = jnp.concatenate([candidates, changed], axis=0)
    all_actions = jax.lax.dynamic_slice_in_dim(
        all_candidates, edit_start, count, axis=1
    )[:, :, :dim].reshape(n + edited, count * dim)
    qparams = subsample_image_ensemble(
        qkey, params["critic"], settings["num_min_qs"], settings["num_qs"]
    )
    qs = critic.apply(
        {"params": qparams},
        jnp.repeat(encoded, n + edited, axis=0),
        all_actions,
        p=jnp.repeat(states, n + edited, axis=0),
        sample_num=settings["num_min_qs"],
    ).min(axis=0)
    index = jnp.argmax(qs)
    return all_candidates[index], qs, index


class DistributedPolicy:
    rtc_guidance_enabled = True

    def __init__(self, checkpoint, observation, *, beta=5, seed=42, sharpa=False, dual=False):
        self.checkpoint, self.observation, self.beta = checkpoint, observation, beta
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("positive RTC beta required")
        self.clean_prefix, self.action_dim = sharpa, 29 if sharpa else 7
        self.latest_observation = None
        if dual:
            from dual.model import get_config as dual_config
            from single_franka.checkpoint_runtime.pi0_config import Pi0Config

            self.clean_prefix, self.action_dim = True, 58
            config = dual_config(assets_dir=str(checkpoint / "assets"))
            model_config = Pi0Config(**dataclasses.asdict(config.model))
        elif sharpa:
            from single_franka.sharpa_rl import get_config as sharpa_config
            from single_franka.checkpoint_runtime.pi0_config import Pi0Config

            config = sharpa_config(assets_dir=str(checkpoint / "assets"))
            model_config = Pi0Config(**dataclasses.asdict(config.model))
        else:
            values = identity(checkpoint)
            config = get_config(
                assets_dir=str(checkpoint / "assets"),
                asset_id=values["asset_id"],
                rtc_checkpoint=True,
                lora_finetune=True,
            )
            model_config = GuidedConfig(**dataclasses.asdict(config.model))
        self.model_dim = model_config.action_dim
        abstract = nnx.eval_shape(model_config.create, jax.random.key(0))
        self.graphdef, self.template = nnx.split(abstract)
        self.trainable = dict(
            flatten(self.template.filter(config.trainable_filter).to_pure_dict())
        )
        schema = dict(flatten(self.template.to_pure_dict()))
        base = dict(
            flatten(
                model_api.restore_params(
                    checkpoint / "params", restore_type=np.ndarray, dtype=jnp.bfloat16
                )
            )
        )
        self.frozen = {}
        for path, spec in schema.items():
            if path not in self.trainable:
                if path not in base or base[path].shape != spec.shape:
                    raise ValueError("frozen SFT parameter mismatch: " + path)
                self.frozen[path] = jnp.asarray(base[path])
        self.dual_prompts = None
        if dual:
            from dual.replay import PROMPTS

            self.dual_prompts = PROMPTS
            original = {
                k: jnp.zeros(spec.shape, spec.dtype) if "lora" in k
                else jnp.asarray(base[k], spec.dtype)
                for k, spec in self.trainable.items()
            }
            self.base_vla = unflatten({**self.frozen, **original})
        del base
        data = config.data.create(config.assets_dirs, config.model)
        stats = checkpoints.load_norm_stats(checkpoint / "assets", data.asset_id)
        self.input_transform = transforms.compose(
            [
                transforms.InjectDefaultPrompt(observation["prompt"]),
                *data.data_transforms.inputs,
                transforms.Normalize(stats, use_quantiles=data.use_quantile_norm),
                *data.model_transforms.inputs,
            ]
        )
        self.output_transform = transforms.compose(
            [
                *data.model_transforms.outputs,
                transforms.Unnormalize(stats, use_quantiles=data.use_quantile_norm),
                *data.data_transforms.outputs,
            ]
        )
        self.params, self.settings, self.version = None, None, -1
        self.run_id = None
        self.rng = jax.random.key(seed)
        self.rtc_inference_budget_s = 0.4
        self.last_rtc_info = None
        self.host_values, self.dynamic_values = {}, {}

    def install(self, parameters, manifest):
        started = time.monotonic()
        incoming = dict(flatten(parameters["vla"]))
        if incoming.keys() != self.trainable.keys():
            raise ValueError(
                "trainable VLA schema differs from local checkpoint runtime"
            )
        for path, value in incoming.items():
            if value.shape != self.trainable[path].shape:
                raise ValueError("VLA shape mismatch: " + path)
        settings = manifest["settings"]
        if settings["N"] != 8 or settings["n_edit_samples"] != 8:
            raise ValueError("this local runtime requires N=8 and 8 edit candidates")
        if self.settings is not None and settings != self.settings:
            raise ValueError("inference architecture changed during the run")
        host_values = dict(flatten(parameters))
        dynamic_values = {
            path: self.dynamic_values[path]
            if self.host_values.get(path) is value
            else jnp.asarray(value)
            for path, value in host_values.items()
        }
        staged = unflatten(dynamic_values)
        jax.block_until_ready(staged)
        if self.settings is None:
            self.settings = settings
            definitions = network_definitions(settings)
            self.select = jax.jit(partial(select_candidates, definitions, settings))
            graphdef, template, beta = self.graphdef, self.template, self.beta

            def sample(params, obs, key, target, weights, prefix_length=0):
                state = jax.tree.map(lambda x: x, template)
                state.replace_by_pure_dict(params)
                model = nnx.merge(graphdef, state)
                kwargs = (
                    dict(prefix_actions=target, prefix_length=prefix_length)
                    if self.clean_prefix
                    else dict(
                        rtc_actions=target, rtc_weights=weights, guidance_beta=beta
                    )
                )
                return jax.vmap(lambda k: model.sample_actions(k, obs, **kwargs))(
                    jax.random.split(key, 8)
                )[:, 0]

            self.sample = jax.jit(sample, static_argnames=("prefix_length",))
            if self.dual_prompts:
                def sample_base(params, obs, key, target, prefix_length):
                    state = jax.tree.map(lambda x: x, template)
                    state.replace_by_pure_dict(params)
                    model = nnx.merge(graphdef, state)
                    return model.sample_actions(
                        key, obs, prefix_actions=target, prefix_length=prefix_length
                    )[0]

                self.sample_base = jax.jit(sample_base, static_argnames=("prefix_length",))
        staged["vla"] = unflatten({**self.frozen, **dict(flatten(staged["vla"]))})
        previous = self.params, self.version, self.run_id
        self.params, self.version, self.run_id = (
            staged,
            manifest["version"],
            manifest["run_id"],
        )
        try:
            self(
                self.observation,
                rtc_context=dict(protocol=1, has_previous=False),
                warmup=True,
            )
            state = self.observation["observation/state"]
            if self.clean_prefix and self.action_dim == 29:
                state = state[list(range(7)) + list(range(14, 36))]
            reference = np.tile(state, (50, 1))
            context = dict(
                protocol=1,
                has_previous=True,
                reference_actions=reference,
                delay_steps=8,
                overlap_steps=42,
                source_inference_id="warmup",
            )
            self(self.observation, rtc_context=context, warmup=True)
            if self.clean_prefix:
                for length in range(1, 11):
                    self(
                        self.observation,
                        rtc_context={**context, "delay_steps": length},
                        warmup=True,
                    )
            if self.dual_prompts:
                for length in range(11):
                    self(
                        {**self.observation, "prompt": self.dual_prompts[1]},
                        rtc_context={**context, "delay_steps": length, "has_previous": bool(length)},
                        warmup=True,
                    )
            samples = []
            for _ in range(3):
                t = time.monotonic()
                self(self.observation, rtc_context=context, warmup=True)
                samples.append(time.monotonic() - t)
            self.rtc_inference_budget_s = max(samples) + 0.05
        except BaseException:
            self.params, self.version, self.run_id = previous
            raise
        self.host_values, self.dynamic_values = host_values, dynamic_values
        return dict(
            install_and_warmup_s=time.monotonic() - started,
            warmed_p95_s=float(np.percentile(samples, 95)),
        )

    def __call__(self, observation, *, rtc_context, warmup=False):
        started = time.monotonic()
        if self.params is None or rtc_context.get("protocol") != 1:
            raise RuntimeError("complete policy and RTC context required")
        raw = dict(observation)
        use_base = False
        if self.dual_prompts:
            if raw.get("prompt") not in self.dual_prompts:
                raise ValueError("Missing or unknown dual subtask")
            use_base = raw["prompt"] != self.dual_prompts[0]
        weights = np.zeros((50, self.model_dim), np.float32)
        info = dict(
            protocol=1,
            algorithm="trained_clean_prefix"
            if self.clean_prefix
            else "original_rtc_vjp_soft_mask",
            guided=False,
            delay_steps=0,
            overlap_steps=0,
            policy_version=self.version,
            policy_run_id=self.run_id,
        )
        if rtc_context.get("has_previous"):
            reference = np.asarray(rtc_context["reference_actions"], np.float32)
            delay, overlap = rtc_context["delay_steps"], rtc_context["overlap_steps"]
            if (
                reference.shape != (50, self.action_dim)
                or not np.isfinite(reference).all()
                or not 0 < delay <= overlap <= 50
            ):
                raise ValueError("invalid aligned RTC reference")
            if self.clean_prefix and (type(delay) is not int or not 1 <= delay <= 10):
                raise ValueError(
                    "committed Sharpa prefix exceeds the trained 1..10 range"
                )
            raw["actions"] = reference.copy()
            mask = np.asarray(soft_mask(50, delay, overlap))
            weights[:, : self.action_dim] = mask[:, None]
            info.update(
                guided=True,
                delay_steps=delay,
                overlap_steps=overlap,
                source_inference_id=rtc_context["source_inference_id"],
                reference_actions=reference,
                temporal_weights=mask,
            )
        inputs = self.input_transform(raw)
        target = jnp.asarray(inputs.pop("actions", np.zeros((50, self.model_dim), np.float32)))[
            None
        ]
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)
        obs = model_api.Observation.from_dict(inputs)
        self.rng, key, qkey = jax.random.split(self.rng, 3)
        sample_started = time.monotonic()
        if use_base:
            length = rtc_context["delay_steps"] if rtc_context.get("has_previous") else 0
            raw_action = self.sample_base(self.base_vla, obs, key, target, prefix_length=length)
            result = self.output_transform(
                dict(state=np.asarray(inputs["state"][0]), actions=np.asarray(raw_action))
            )["actions"]
            if result.shape != (50, self.action_dim) or not np.isfinite(result).all():
                raise ValueError("Invalid base action")
            if length:
                np.testing.assert_allclose(result[:length], reference[:length], atol=1e-5, rtol=1e-5)
            info.update(edit_enabled=False, policy_version=0, policy_run_id="base",
                        prefix_length=length, conditioned=bool(length))
            self.last_rtc_info = info
            return np.asarray(result, np.float32)
        candidates = self.sample(
            self.params["vla"],
            obs,
            key,
            target,
            jnp.asarray(weights)[None],
            prefix_length=rtc_context.get("delay_steps", 0)
            if self.clean_prefix and rtc_context.get("has_previous")
            else 0,
        )
        length = (
            rtc_context.get("delay_steps", 0)
            if self.clean_prefix and rtc_context.get("has_previous")
            else 0
        )
        origin_state = np.asarray(inputs["state"][0])
        sample_ready = None
        if self.clean_prefix and (self.latest_observation is not None or warmup):
            candidates = np.asarray(candidates)
            sample_ready = time.monotonic()
            if warmup:
                latest = self.observation
                latest_source_time = rtc_context.get("source_state_time_s", 0.0)
            else:
                latest, latest_source_time = self.latest_observation()
            if (
                length
                and not warmup
                and (latest_source_time - rtc_context["source_state_time_s"] + 0.05)
                * 30
                > length
            ):
                raise TimeoutError(
                    "clean prefix expired before latest-observation editing"
                )
            converted = [
                self.output_transform(
                    dict(state=origin_state, actions=np.asarray(value))
                )["actions"]
                for value in candidates
            ]
            refreshed = self.input_transform({**latest, "actions": np.stack(converted)})
            candidates = jnp.asarray(refreshed.pop("actions"))
            inputs = jax.tree.map(
                lambda x: jnp.asarray(x)[None],
                refreshed,
            )
            obs = model_api.Observation.from_dict(inputs)
            info["editor_source_state_time_s"] = latest_source_time
        select_started = time.monotonic()
        cameras = self.settings["critic_camera_keys"]
        images = jnp.concatenate([obs.images[k] for k in cameras], axis=-1)
        action, qs, index = self.select(
            {key: self.params[key] for key in ("encoder", "editor", "critic")},
            images,
            inputs["state"][:, :self.model_dim],
            candidates,
            qkey,
            edit_start=length,
        )
        if self.version == 0:
            action, index = candidates[0], jnp.array(0)
        result = self.output_transform(
            dict(state=np.asarray(inputs["state"][0]), actions=np.asarray(action))
        )["actions"]
        if (
            result.shape != (50, self.action_dim)
            or not np.isfinite(result).all()
            or not np.isfinite(np.asarray(qs)).all()
        ):
            raise ValueError("non-finite local EXPO inference")
        if self.clean_prefix:
            error = (
                0.0
                if not length
                else float(np.max(abs(result[:length] - reference[:length])))
            )
            if error > 1e-4:
                raise RuntimeError("EXPO editor changed the committed Sharpa prefix")
            info.update(
                conditioned=bool(length),
                prefix_length=length,
                max_prefix_error_rad=error,
                source_state_time_s=rtc_context.get("source_state_time_s"),
                source_inference_id=rtc_context.get("source_inference_id")
                if length
                else None,
                editor_window_start=length,
            )
        info.update(
            selected_candidate=int(index),
            q_values=np.asarray(qs),
            edit_enabled=self.version > 0,
            timing=dict(
                input_transform_s=sample_started - started,
                vla_sample_s=None
                if sample_ready is None
                else sample_ready - sample_started,
                editor_refresh_s=None
                if sample_ready is None
                else select_started - sample_ready,
                editor_and_output_s=time.monotonic() - select_started,
            ),
        )
        self.last_rtc_info = info
        return np.asarray(result, np.float32)

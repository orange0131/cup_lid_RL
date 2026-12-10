"""Heavy GPU backend; importing client/rewards never imports JAX or EXPO-FT."""
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from expo_ft.agents.alg.expo_ft import EXPOLearner, save_checkpoint
from expo_ft.agents.alg.agent import initialize_checkpoint_dir
from expo_ft.utils.train_utils import FlexibleCheckpointWeightLoader
from openpi.training import sharding
from openpi.shared import normalize

from .model import FixedData, FrankaPi05, franka_config
from .transforms import MODEL_CAMERAS, transform_window
from .types import CAMERAS, Observation


class FrankaLearner(EXPOLearner):
    def sample_batch_actions(self, batch):
        # Pi05 can put discretized joint state in its prompt. Bootstrap actions
        # must use tokens for the next observation, not the start of this window.
        batch = dict(batch)
        for key in ("tokenized_prompt", "tokenized_prompt_mask", "token_ar_mask", "token_loss_mask"):
            if f"next_{key}" in batch:
                batch[key] = batch[f"next_{key}"]
        return super().sample_batch_actions(batch)


def synthetic_observation(instruction):
    return Observation(np.zeros(54, np.float32), {k: np.zeros((224, 224, 3), np.uint8) for k in CAMERAS},
                       0., {k: 0. for k in CAMERAS}, instruction)


def scalar_metrics(info):
    result = {}
    for key, value in info.items():
        if isinstance(value, str):
            result[key] = value
        else:
            array = np.asarray(value)
            if array.size == 1:
                scalar = array.item()
                result[key] = scalar if np.isfinite(scalar) else None
    return result


class ExpoBackend:
    def __init__(self, args, *, config_factory=None):
        devices = jax.devices()
        if len(devices) < 2 or any(d.platform != "gpu" for d in devices):
            raise RuntimeError("async training requires at least two GPUs: GPU0 rollout, remaining GPUs learner")
        update_devices = devices[1:]
        if len(update_devices) % args.fsdp_devices or args.batch_size % len(update_devices):
            raise ValueError("learner device count must divide batch_size and be divisible by fsdp_devices")
        self.mesh = jax.sharding.Mesh(np.array(update_devices).reshape(-1, args.fsdp_devices),
                                     (sharding.BATCH_AXIS, sharding.FSDP_AXIS))
        self.data_sharding = jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
        replicated = jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec())
        self.replicated_sharding = replicated
        config = config_factory() if config_factory else franka_config(args.norm_stats, args.horizon)
        if config.model.action_dim != 54 or config.model.action_horizon != args.horizon or not config.model.pi05:
            raise ValueError("model config must be Pi05 with action_dim=54 and the requested horizon")
        data = config.data.create(config.assets_dirs, config.model)
        data = replace(data, norm_stats=normalize.deserialize_json(Path(args.norm_stats).read_text()))
        config = replace(config, data=FixedData(data),
                         weight_loader=FlexibleCheckpointWeightLoader(str(Path(args.checkpoint).resolve() / "params")))
        self.config = config
        self.actor, actor_state, _ = FrankaPi05.initialize(
            config, self.mesh, jax.random.PRNGKey(args.seed), data_sharding=self.data_sharding,
            replicated_sharding=replicated, default_prompt=args.instruction,
            freeze_pi05_encoder=True, infer_device=devices[0],
        )
        self.actor.action_dim = self.actor.state_dim = 54
        # Immutable target copy: optimizer updates donate actor buffers, so the
        # initial target must have independent storage.
        target = jax.tree.map(lambda x: x.copy(), self.actor.get_params(actor_state))
        example = synthetic_observation(args.instruction)
        raw = example.model_input()
        raw["observation/state"] = np.linspace(-.2, .2, 54, dtype=np.float32)
        expected_actions = np.tile(raw["observation/state"] + .01, (args.horizon, 1))
        raw["actions"] = expected_actions.copy()
        transformed = self.actor.transform(raw)
        images = np.concatenate([transformed["image"][k] for k in MODEL_CAMERAS], axis=-1)
        if images.shape[:2] != (224, 224):
            raise ValueError("this runtime expects the SFT model's image resize to be 224x224")
        # Fail before connecting a robot if the custom SFT pipeline cannot roundtrip
        # absolute targets, or its model-facing fields differ from our replay schema.
        roundtrip = self.actor.output_transforms({"state": transformed["state"].copy(),
                                                  "actions": transformed["actions"].copy()})["actions"]
        if not np.allclose(roundtrip, expected_actions, atol=1e-4):
            raise ValueError("SFT action transforms failed their absolute-action roundtrip")
        kwargs = dict(
            num_qs=10, num_min_qs=2, critic_layer_norm=True, N=8, n_edit_samples=8,
            edit_scale=args.edit_scale, actor_lr=3e-4, critic_lr=3e-4,
            latent_dim_image=512, latent_dim_state=64, encoder_stage_sizes=(3, 4, 6, 3),
            encoder_num_filters=64, hidden_dims=(256, 256, 256), include_state=True,
            actor_drop=0.0, discount=args.discount, actor_success_only=not args.actor_all_episodes,
            critic_camera_keys=MODEL_CAMERAS,
        )
        self.learner = FrankaLearner.create(
            args.seed, images.astype(np.float32) / 127.5 - 1., np.zeros((args.horizon, 54), np.float32),
            np.zeros(54, np.float32), actor=self.actor, actor_train_state=actor_state,
            target_actor_params=target, action_horizon=args.horizon, resize_size=224,
            freeze_encoder=True, mesh=self.mesh, data_sharding=self.data_sharding,
            replicated_sharding=replicated, replan_steps=args.replan_steps,
            default_prompt=args.instruction, edit_action_xyzg=False, **kwargs,
        )
        # No learner state is mutated from rollout; only its RNG and published cache.
        self.sampler = self.learner.replace(rng=jax.random.PRNGKey(args.seed + 1))
        self.initial_snapshot = self.learner._infer_cache
        self.utd_ratio = args.utd_ratio
        self.manager = None
        self.checkpoint_dir = Path(args.output).resolve() / "checkpoints"
        self._saved_version = None

    def sample(self, observation, snapshot, *, only_base):
        agent = self.sampler.replace(_infer_cache=snapshot)
        actions, self.sampler, info = agent.sample_actions(observation.model_input(), only_base_actions=only_base)
        return np.asarray(actions), scalar_metrics(info)

    def _batch(self, windows):
        rows = [transform_window(window, self.actor.transform) for window in windows]
        batch = jax.tree.map(lambda *values: np.stack(values), *rows)
        for key in ("image", "next_image"):
            batch[key] = {k: v.astype(np.float32) / 127.5 - 1. if v.dtype == np.uint8 else v
                          for k, v in batch[key].items()}
        return jax.device_put(batch, self.data_sharding)

    def update(self, windows, actor_windows):
        batch = self._batch(windows)
        actor_batch = self._batch(actor_windows) if actor_windows is not None else None
        with self.mesh:
            self.learner = self.learner.replace(rng=jax.device_put(self.learner.rng, self.replicated_sharding))
            self.learner, info = self.learner.update(self.learner, batch, self.utd_ratio, actor_batch)
        jax.block_until_ready(self.learner)
        return self.learner._infer_cache, scalar_metrics(info)

    def save(self, version):
        if version == self._saved_version:
            return
        if self.manager is None:
            self.manager, _ = initialize_checkpoint_dir(self.checkpoint_dir, keep_period=None,
                                                         overwrite=False, resume=False)
        save_checkpoint(self.manager, self.learner.replace(_infer_cache=None), version)
        self.manager.wait_until_finished()
        self._saved_version = version

    def close(self):
        if self.manager is not None:
            self.manager.close()
            self.manager = None

#! /usr/bin/env python
"""Online RL fine-tuning of a pi0.5 policy on the real robot, with env stepping and
gradient updates on separate threads, optionally using an external local actor."""
import logging
import importlib
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import tqdm
from absl import app, flags

from ml_collections import config_flags

import jax
import etils.epath as epath

import wandb
from expo_ft.agents import initialize_checkpoint_dir
from expo_ft.agents.alg.batch_utils import CRITIC_CAMERA_KEYS
from expo_ft.data.replay_buffer import create_replay_buffer, _critic_key_to_storage
from expo_ft.data.batch_processor import BatchProcessor
from expo_ft.env.env_client import EnvClientWrapper
from expo_ft.env.droid_utils import process_droid_dataset
from expo_ft.utils.log_utils import EpisodeState, TrainingStats
from expo_ft.utils.loop_utils import AsyncChunkSampler, EpisodeSink
from expo_ft.utils.checkpoint_requests import CheckpointRequests, wait_with_checkpoints
from expo_ft.utils.update_schedule import EpisodeUpdateSchedule
from expo_ft.utils.learner_timing import LearnerTiming
from expo_ft.utils.timer import Timer
from expo_ft.utils.train_utils import (
    get_batch_info, init_logging, init_wandb, set_compilation_cache_dir,
)
from expo_ft.agents.vla.pi05 import build_pi05

import openpi.training.sharding as openpi_sharding

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

FLAGS = flags.FLAGS

flags.DEFINE_string("project_name", "expo-ft", "wandb project name.")
flags.DEFINE_string("run_name", None, "Optional wandb run name.")
flags.DEFINE_float("offline_ratio", 0.0, "Offline batch fraction; 0 inserts dataset into online replay buffer.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_integer("offline_smoke_steps", 0, "Validate complete EXPO updates and exit before creating any robot connection.")
flags.DEFINE_boolean("external_actor", False, "Move complete rollout inference to a local actor; all visible GPUs train.")
flags.DEFINE_boolean("shadow_rpc", False, "Bounded single-Franka shadow inference; never request robot actions or insert online replay.")
flags.DEFINE_enum("rollout_mode", "train", ["train", "vla_only"], "Use EXPO training or fixed base-VLA RTC evaluation.")
flags.DEFINE_integer("rollout_episodes", 1, "Number of attempted RTC episodes in vla_only mode.")
flags.DEFINE_boolean("rollout_dry_run", False, "In vla_only mode, validate offline inference and exit before connecting to a robot.")
flags.DEFINE_float("ep_timeout_secs", 120.0, "Pause update thread if no episode finishes within this many seconds. 0 to disable.")
flags.DEFINE_integer("batch_size", 64, "Mini batch size.")
flags.DEFINE_integer("transitions_per_update", 0, "Accepted transitions per learner call; 0 disables K credits and uses fixed batches or asynchronous updates.")
flags.DEFINE_integer("collection_episodes_per_batch", 1, "Accepted episodes collected with fixed weights before releasing a training batch.")
flags.DEFINE_integer("updates_per_batch", 0, "Fixed learner calls per collection batch; requires transitions_per_update=0. 0 keeps the existing schedule.")
flags.DEFINE_integer("replay_prefetch_batches", 3, "Number of replay batches prefetched on training devices.")
flags.DEFINE_enum("learner_timing", "off", ["off", "aggregate", "staged"],
                  "Persist synchronized learner phase timings; staged separates critic, VLA and edit updates.")
flags.DEFINE_integer("max_steps", 100_000, "Number of training steps.")
flags.DEFINE_integer("num_data", 0, "Max number of offline demo episodes to load (0 = all).")
flags.DEFINE_boolean("tqdm", True, "Use tqdm progress bar.")
flags.DEFINE_boolean("checkpoint_model", False, "Save agent checkpoint during training.")
flags.DEFINE_integer("checkpoint_interval", 0, "Save agent checkpoint every N steps at episode boundaries; 0 disables step interval saving.")
flags.DEFINE_integer("checkpoint_episode_interval", 0, "Save a checkpoint every N accepted episodes in batch collection mode; requires checkpoint_interval=0. 0 disables episode interval saving.")
flags.DEFINE_boolean("checkpoint_buffer", False, "Save agent replay buffer on evaluation.")
flags.DEFINE_integer("utd_ratio", 20, "Update to data ratio.")
flags.DEFINE_integer("keep_period", None, "Keep checkpoints every N steps.")
flags.DEFINE_boolean("overwrite", False, "Overwrite existing checkpoint directory.")
flags.DEFINE_boolean("resume", False, "Resume training from checkpoint.")
flags.DEFINE_string("output_dir", "./logs", "Directory for logs and checkpoints.")
flags.DEFINE_integer("replay_capacity", 10000, "Transitions per replay buffer; independent of max_steps.")
flags.DEFINE_integer("fsdp_devices", 1, "Number of FSDP devices for sharding.")

flags.DEFINE_string("client_host", "0.0.0.0", "Bind host to listen on; the rollout client dials in.")
flags.DEFINE_integer("client_port", 8102, "Bind port to listen on.")

flags.DEFINE_integer("replan_steps", 8, "Number of replan steps for evaluation.")
flags.DEFINE_integer(
    "delay", 0,
    "Simulated main-actor inference latency (env-steps) for RealTimeEXPOFTLearner. "
    "0 <= delay <= replan_steps. >0 enables the delayed + prefix-inpainted "
    "rollout and the matching delayed critic backup. Ignored by other learners.",
)
flags.DEFINE_float("sim_latency", 0.0, "Simulated extra inference latency in ms added to each sample_actions call; 0 disables.")

flags.DEFINE_string("dataset_path", "", "Path to the dataset.")
config_flags.DEFINE_config_file(
    "config",
    "configs/model/expo_ft_pi_config.py",
    "File path to the training hyperparameter configuration.",
    lock_config=False,
)

config_flags.DEFINE_config_file(
    "config_task",
    "configs/task/pick.py",
    "File path to the task configuration.",
    lock_config=False,
)


def main(_):
    init_logging()
    vla_only = FLAGS.rollout_mode == "vla_only"
    external_actor = FLAGS.external_actor
    if FLAGS.checkpoint_episode_interval < 0:
        raise ValueError("checkpoint_episode_interval must be nonnegative")
    if FLAGS.checkpoint_episode_interval and (
            FLAGS.checkpoint_interval != 0 or not FLAGS.updates_per_batch
            or not getattr(FLAGS.config_task, "local_rtc", False)):
        raise ValueError("episode checkpoints require RTC batch collection and checkpoint_interval=0")
    if (getattr(getattr(FLAGS.config_task, "control_contract", None), "rtc_prefix_protocol", None) == 1
            and not external_actor and not FLAGS.offline_smoke_steps):
        raise ValueError("Sharpa clean-prefix rollout requires --external_actor and the local Sharpa actor")
    if external_actor and (vla_only or FLAGS.shadow_rpc or FLAGS.config.model_cls != "EXPOLearner"
            or not getattr(FLAGS.config_task, "local_rtc", False)
            or not (FLAGS.transitions_per_update > 0 or FLAGS.updates_per_batch > 0)):
        raise ValueError("external actor requires EXPO RTC training and a positive learner budget")
    if vla_only:
        if (not getattr(FLAGS.config_task, "local_rtc", False) or FLAGS.resume
                or FLAGS.offline_smoke_steps or FLAGS.shadow_rpc or FLAGS.rollout_episodes < 1):
            raise ValueError("vla_only requires local RTC, a new SFT run, positive rollout_episodes, and no smoke/shadow mode")
    elif FLAGS.rollout_dry_run:
        raise ValueError("rollout_dry_run requires rollout_mode=vla_only")
    assert FLAGS.offline_ratio >= 0.0 and FLAGS.offline_ratio <= 1.0
    from single_franka.expert_data import validate_mix
    expert_settings = validate_mix(
        None if vla_only else getattr(FLAGS.config_task, "vla_expert", None), batch_size=FLAGS.batch_size,
        offline_ratio=FLAGS.offline_ratio,
        actor_success_only=getattr(FLAGS.config, "actor_success_only", False),
        model_cls=FLAGS.config.model_cls,
        seed_replay=getattr(FLAGS.config_task, "seed_replay", True),
    )
    set_compilation_cache_dir(f"async-{FLAGS.config.model_cls}")

    num_gpus = jax.device_count()
    if num_gpus < 2:
        raise ValueError(
            f"At least 2 GPUs required (1 for sampling, rest for updates), got {num_gpus}"
        )
    sample_device = jax.devices()[0]
    update_devices = jax.devices() if external_actor else jax.devices()[1:]
    num_update = len(update_devices)
    if num_update % FLAGS.fsdp_devices != 0:
        raise ValueError(
            f"Number of update devices ({num_update}) must be divisible by "
            f"fsdp_devices ({FLAGS.fsdp_devices})"
        )
    if FLAGS.batch_size % num_update != 0:
        raise ValueError(
            f"Batch size {FLAGS.batch_size} must be divisible by "
            f"the number of update devices {num_update}"
        )
    mesh = jax.sharding.Mesh(
        np.array(update_devices).reshape(num_update // FLAGS.fsdp_devices, FLAGS.fsdp_devices),
        (openpi_sharding.BATCH_AXIS, openpi_sharding.FSDP_AXIS),
    )
    logging.info("Device layout: sampling on %s, updates on %s", "external local actor" if external_actor else sample_device, update_devices)

    data_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(openpi_sharding.DATA_AXIS)
    )
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )

    # Fail before loading a large model if this host's NCCL setup is unusable.
    collective_probe = jax.pmap(
        lambda x: jax.lax.psum(x, "update_devices"),
        axis_name="update_devices", devices=update_devices,
    )(np.arange(num_update, dtype=np.float32))
    expected_sum = num_update * (num_update - 1) / 2
    if not np.all(np.asarray(jax.device_get(collective_probe)) == expected_sum):
        raise RuntimeError("Update-device collective preflight failed")
    # FSDP resharding also uses AllToAll/SendRecv; a scalar psum cannot detect
    # Blackwell shared-memory faults in an older NCCL SendRecv kernel.
    exchange_input = np.arange(num_update * num_update * 32, dtype=np.float32).reshape(num_update, num_update, 32)
    exchange_output = jax.pmap(
        lambda x: jax.lax.all_to_all(x, "update_devices", split_axis=0, concat_axis=0),
        axis_name="update_devices", devices=update_devices,
    )(exchange_input)
    np.testing.assert_array_equal(np.asarray(jax.device_get(exchange_output)), exchange_input.transpose(1, 0, 2))
    logging.info("COLLECTIVE_PREFLIGHT_PASSED: %d update devices; psum and all_to_all", num_update)

    log_dir = os.path.join(FLAGS.output_dir, FLAGS.run_name)
    os.makedirs(log_dir, exist_ok=True)
    train_video_dir = os.path.join(log_dir, "train_videos")
    os.makedirs(train_video_dir, exist_ok=True)
    checkpoint_dir = os.path.join(log_dir, "checkpoints")
    # The checkpoint manager creates this directory and enforces resume/overwrite.

    checkpoint_dir_path = epath.Path(checkpoint_dir)
    checkpoint_manager, resuming = initialize_checkpoint_dir(
        checkpoint_dir_path,
        keep_period=FLAGS.keep_period,
        overwrite=FLAGS.overwrite,
        resume=FLAGS.resume,
    )
    timing_recorder = (
        LearnerTiming(os.path.join(log_dir, "phase_timing.jsonl"), mode=FLAGS.learner_timing)
        if FLAGS.learner_timing != "off" else None
    )
    if timing_recorder is not None and FLAGS.config.model_cls != "EXPOLearner":
        raise ValueError("learner timing currently requires EXPOLearner")
    if timing_recorder:
        timing_recorder.record("configuration", "run", batch_size=FLAGS.batch_size,
                               utd_ratio=FLAGS.utd_ratio, k=FLAGS.transitions_per_update,
                               collection_episodes_per_batch=FLAGS.collection_episodes_per_batch,
                               updates_per_batch=FLAGS.updates_per_batch,
                               checkpoint_interval=FLAGS.checkpoint_interval,
                               checkpoint_episode_interval=FLAGS.checkpoint_episode_interval,
                               fsdp_devices=FLAGS.fsdp_devices,
                               devices=[str(d) for d in jax.devices()],
                               memory_fraction=os.environ.get("XLA_CLIENT_MEM_FRACTION"),
                               preallocate=os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"))

    def phase(name, **fields):
        return timing_recorder.span(name, **fields) if timing_recorder else nullcontext()

    if dict(getattr(FLAGS.config, "pi05_config_kwargs", {})).get("lora_finetune"):
        from expo_ft.utils.train_utils import build_pi05_config
        from single_franka.training_contract import bind_training_contract
        _, training_config, _, _ = build_pi05_config(FLAGS.config)
        bind_training_contract(checkpoint_dir_path, training_config, resuming=resuming)

    if getattr(FLAGS.config_task, "local_rtc", False):
        from single_franka.training_contract import bind_sampling_contract
        bind_sampling_contract(
            checkpoint_dir_path,
            autonomous_only=getattr(FLAGS.config, "vla_autonomous_only", False),
            allow_missing=getattr(FLAGS.config, "vla_allow_missing", False),
            resuming=resuming,
        )

    expert_manifest = None
    if expert_settings is not None:
        from single_franka.expert_data import select_latest, select_sharpa_latest, bind_expert_contract
        profile = FLAGS.config_task.control_contract
        selection_args = dict(count=expert_settings["latest_episodes"], horizon=50,
            model_contract={key: profile[key] for key in (
                "checkpoint_identity_sha256", "normalization_sha256", "training_action_semantics",
            )},
        )
        expert_manifest = (select_sharpa_latest(expert_settings["dataset_roots"], os.environ["EXPO_SFT_CHECKPOINT"], **selection_args)
                           if profile.get("physical_action_dim") == 29 else select_latest(FLAGS.dataset_path, **selection_args))
        bind_expert_contract(checkpoint_dir_path, expert_manifest, expert_settings, resuming=resuming)
        logging.info("VLA selection: episodes %s; batch=16 expert + 48 online success; critic/edit actor online only",
                     [ep["episode_index"] for ep in expert_manifest["episodes"]])
    elif getattr(FLAGS.config_task, "local_rtc", False):
        from single_franka.expert_data import bind_expert_contract
        bind_expert_contract(checkpoint_dir_path, None, None, resuming=resuming)

    if getattr(FLAGS.config_task, "local_rtc", False):
        from single_franka.motion_reward import bind_reward_version
        bind_reward_version(
            checkpoint_dir_path, getattr(FLAGS.config_task, "motion_reward", None),
            resuming=resuming,
        )
        from single_franka.task_reward import bind_task_reward
        bind_task_reward(
            checkpoint_dir_path, getattr(FLAGS.config_task, "task_reward", None),
            resuming=resuming,
        )

    init_wandb(checkpoint_dir_path, resuming, FLAGS.project_name, FLAGS.run_name)
    wandb.config.update(FLAGS.flag_values_dict(), allow_val_change=resuming)

    dataset_loader = getattr(FLAGS.config_task, "dataset_loader", None)
    if dataset_loader:
        module, attribute = dataset_loader.split(":")
        dataset = getattr(importlib.import_module(module), attribute)(
            FLAGS.dataset_path, FLAGS.config_task, num_data=FLAGS.num_data)
    elif FLAGS.config_task.env_type == "droid":
        dataset = process_droid_dataset(
            FLAGS.dataset_path,
            FLAGS.config_task,
            num_data=FLAGS.num_data,
        )
    elif FLAGS.config_task.env_type == "dual_ur":
        from dual_ur.data import process_dual_ur_dataset
        dataset = process_dual_ur_dataset(FLAGS.dataset_path, FLAGS.config_task, num_data=FLAGS.num_data)
    else:
        raise ValueError(f"Unsupported dataset type: {FLAGS.config_task.env_type}")
    if not dataset:
        raise ValueError(f"No demos loaded from {FLAGS.dataset_path}.")
    example_action = dataset[0]['actions'][np.newaxis]
    initialization_example = dataset[0]
    seed_replay = getattr(FLAGS.config_task, "seed_replay", True)
    if getattr(FLAGS.config_task, "synthetic_validation", False) and not FLAGS.offline_smoke_steps:
        raise ValueError("synthetic validation data cannot be used for robot rollout")

    model_cls = FLAGS.config.model_cls
    local_rtc = getattr(FLAGS.config_task, "local_rtc", False)
    expected_execution_steps = int(getattr(FLAGS.config_task, "control_contract", {}).get("execution_steps", 8))
    if local_rtc and (model_cls != "EXPOLearner" or FLAGS.replan_steps != expected_execution_steps or FLAGS.delay != 0):
        raise ValueError(
            "local latest-wins RTC requires EXPOLearner with H=50, "
            f"C={expected_execution_steps}, and delay=0"
        )
    if (FLAGS.transitions_per_update < 0 or FLAGS.replay_prefetch_batches < 1
            or FLAGS.collection_episodes_per_batch < 1 or FLAGS.updates_per_batch < 0):
        raise ValueError("nonnegative K and positive replay prefetch required")
    if (FLAGS.transitions_per_update or FLAGS.updates_per_batch) and not local_rtc:
        raise ValueError("episode update credits require local RTC")
    if FLAGS.collection_episodes_per_batch != 1 and not FLAGS.updates_per_batch:
        raise ValueError("collection batches require a positive updates_per_batch")
    if (FLAGS.updates_per_batch and not FLAGS.offline_smoke_steps
            and FLAGS.replay_capacity < FLAGS.collection_episodes_per_batch * getattr(
                FLAGS.config_task, "max_episode_steps", FLAGS.config_task.auto_reset_steps)):
        raise ValueError("replay_capacity must retain a complete collection batch before training")
    _schedule = (
        EpisodeUpdateSchedule(threading.Condition(), FLAGS.transitions_per_update,
                              episodes_per_batch=FLAGS.collection_episodes_per_batch,
                              updates_per_batch=FLAGS.updates_per_batch)
        if FLAGS.transitions_per_update or FLAGS.updates_per_batch else None
    )
    # BCLearner uses human-intervention chunks for the actor batch only (no critic).
    use_dagger_hil_sampling = model_cls == "BCLearner"
    if model_cls == "BCLearner":
        from expo_ft.agents.alg.bc import load_agent, restore_checkpoint, save_checkpoint
    elif model_cls == "EXPOLearner":
        from expo_ft.agents.alg.expo_ft import load_agent, restore_checkpoint, save_checkpoint
    elif model_cls == "RealTimeEXPOFTLearner":
        from expo_ft.agents.alg.realtime_expo_ft import load_agent, restore_checkpoint, save_checkpoint
    else:
        raise ValueError(f"Unsupported model class: {model_cls}")

    # Same string run_client returns as task_description, without needing the env yet.
    task_description = FLAGS.config_task.language_instruction

    with phase("vla_initialization"):
        actor, actor_train_state, target_actor_params, agent_kwargs, vla_metadata = build_pi05(
            FLAGS.config, FLAGS.seed, mesh, data_sharding, replicated_sharding,
            resuming, task_description,
        )
        if not resuming:
            jax.block_until_ready((actor_train_state, target_actor_params))
    if vla_only:
        from single_franka.vla_rollout import VlaOnlyPolicy, run as run_vla_only
        policy = VlaOnlyPolicy(actor, actor_train_state, seed=FLAGS.seed,
                               action_dim=example_action.shape[-1], resize_size=vla_metadata["resize_size"])
        del actor_train_state, target_actor_params
        try:
            with phase("vla_only_warmup"):
                policy(dict(dataset[0]["observations"]))
            run_vla_only(
                policy, FLAGS.config_task, host=FLAGS.client_host, port=FLAGS.client_port,
                episodes=FLAGS.rollout_episodes, dry_run=FLAGS.rollout_dry_run,
                output=os.path.join(log_dir, "vla_rollout.json"),
            )
        finally:
            checkpoint_manager.close()
            wandb.finish()
        return
    from single_franka.training_contract import parameter_report
    trainable_report = parameter_report(actor_train_state, actor.train_config)
    with open(os.path.join(log_dir, "trainable_parameters.json"), "w") as report_file:
        import json
        json.dump(trainable_report, report_file, indent=2)
    logging.info("VLA parameter groups: %s", trainable_report["groups"])

    vla_expert_pool = None
    if expert_manifest is not None:
        from single_franka.expert_data import SuccessExpertPool
        with phase("expert_pool_load"):
            vla_expert_pool = SuccessExpertPool(expert_manifest, actor.train_config, seed=FLAGS.seed)
        wandb.config.update({"vla_experts": dict(
            episodes=[ep["episode_index"] for ep in expert_manifest["episodes"]],
            frames=expert_manifest["total_frames"], windows=vla_expert_pool.size,
            **expert_settings,
        )}, allow_val_change=resuming)

    critic_camera_keys = tuple(getattr(FLAGS.config_task, "critic_camera_keys", CRITIC_CAMERA_KEYS))
    rb_args = dict(
        config=FLAGS.config,
        example_action=example_action,
        capacity=FLAGS.replay_capacity,
        task_description=task_description,
        replan_steps=FLAGS.replan_steps,
        seed=FLAGS.seed,
        delay=FLAGS.delay,
        critic_camera_keys=critic_camera_keys,
    )
    if getattr(FLAGS.config_task, "local_rtc", False) and FLAGS.replay_capacity <= getattr(FLAGS.config_task, "max_episode_steps", FLAGS.config_task.auto_reset_steps):
        raise ValueError("replay_capacity must exceed the longest RTC episode to preserve success labels")
    replay_buffer = create_replay_buffer(**rb_args)
    offline_replay_buffer = create_replay_buffer(**rb_args)

    if FLAGS.replay_capacity < len(dataset) or FLAGS.replay_capacity < 2 * FLAGS.replan_steps:
        raise ValueError("replay_capacity must fit seed demos and at least two action chunks")
    actor_success_only = getattr(FLAGS.config, "actor_success_only", False)
    batch_processor = BatchProcessor(
        replay_buffer=replay_buffer,
        offline_replay_buffer=offline_replay_buffer,
        data_sharding=data_sharding,
        batch_size=FLAGS.batch_size,
        utd_ratio=FLAGS.utd_ratio,
        offline_ratio=FLAGS.offline_ratio,
        actor_success_only=actor_success_only,
        use_dagger_hil_sampling=use_dagger_hil_sampling,
        dataset=dataset if seed_replay else [],
        prefetch_batches=FLAGS.replay_prefetch_batches,
        vla_expert_pool=vla_expert_pool,
        vla_expert_batch_size=expert_settings["expert_batch_size"] if expert_settings else 0,
        vla_autonomous_only=getattr(FLAGS.config, "vla_autonomous_only", False),
        vla_allow_missing=getattr(FLAGS.config, "vla_allow_missing", False),
    )

    init_buffer = offline_replay_buffer if offline_replay_buffer._size else replay_buffer
    if not seed_replay:
        init_buffer.insert(initialization_example)
    critic_example = {
        _critic_key_to_storage(k): init_buffer.dataset_dict[_critic_key_to_storage(k)][0][np.newaxis]
        for k in critic_camera_keys
    }
    critic_example["state"] = init_buffer.dataset_dict['state'][0][np.newaxis]
    critic_example["actions"] = init_buffer.dataset_dict['actions'][0][np.newaxis]
    agent_example_observation, agent_example_state, agent_example_action = init_buffer.convert_to_critic_format(
        critic_example)
    actor.action_dim = agent_example_action.squeeze().shape[-1]
    actor.state_dim = agent_example_state.squeeze().shape[-1]
    if not seed_replay:
        init_buffer.clear()

    if model_cls == "RealTimeEXPOFTLearner":
        agent_kwargs["delay"] = FLAGS.delay
    agent_kwargs["critic_camera_keys"] = critic_camera_keys
    if external_actor:
        agent_kwargs["cache_inference"] = False

    agent = load_agent(
        seed=FLAGS.seed,
        example_observation=agent_example_observation.squeeze(),
        example_action=agent_example_action.squeeze(),
        example_state=agent_example_state.squeeze(),
        actor=actor,
        actor_train_state=actor_train_state,
        target_actor_params=target_actor_params,
        agent_kwargs=agent_kwargs,
        metadata=vla_metadata,
        mesh=mesh,
        data_sharding=data_sharding,
        replicated_sharding=replicated_sharding,
        resume=resuming,
        replan_steps=FLAGS.replan_steps,
        default_prompt=task_description,
        edit_action_xyzg=FLAGS.config_task.edit_action_xyzg,
    )
    if external_actor:
        # The learner owns these arrays from here. Keeping startup references
        # would retain the first optimizer/model state after every update.
        del actor_train_state, target_actor_params

    start_step = 0
    if resuming:
        agent = restore_checkpoint(checkpoint_manager, agent)
        steps = tuple(checkpoint_manager.all_steps())
        latest_step = max(steps) if steps else None
        if latest_step is not None:
            start_step = latest_step
            logging.info("Resuming from step %d", start_step)
        batch_processor.restore(checkpoint_dir_path, up_to_step=latest_step)

    if _schedule is not None and resuming:
        schedule_metadata = None
        try:
            checkpoint_metadata = checkpoint_manager.metadata(start_step)
            schedule_metadata = (
                getattr(checkpoint_metadata, "custom_metadata", None) or {}
            ).get("update_schedule")
        except Exception as exc:
            logging.warning("Could not read checkpoint metadata for update schedule: %s", exc)
        _schedule.restore(checkpoint_dir_path / str(start_step), metadata=schedule_metadata)

    # Compile inference before any robot connection or operator-assisted reset.
    _actor_agent = None if external_actor else agent.cache_infer_params()
    if not external_actor and getattr(FLAGS.config_task, "warmup_before_connect", FLAGS.config_task.env_type == "dual_ur"):
        logging.info("Warming up EXPO inference using an offline observation; no robot connected")
        warm_actions, _actor_agent, _ = _actor_agent.sample_actions(dict(dataset[0]["observations"]))
        warm_actions = np.asarray(jax.device_get(warm_actions))
        if warm_actions.shape != (vla_metadata["action_horizon"], example_action.shape[-1]) or not np.isfinite(warm_actions).all():
            raise ValueError(f"Inference contract failed: {warm_actions.shape}")
        del warm_actions

    if FLAGS.offline_smoke_steps:
        if external_actor:
            from single_franka.validate_distributed import run as validate_update
        else:
            from scripts.lemon.validate_update import run as validate_update
        validation_initial = [agent]
        if external_actor:
            agent = None
        agent = validate_update(
            validation_initial.pop(), batch_processor, dataset[0]["observations"],
            steps=FLAGS.offline_smoke_steps, utd_ratio=FLAGS.utd_ratio,
            replicated_sharding=replicated_sharding,
            output=os.path.join(log_dir, "update_validation.json"),
            expected_action_shape=(vla_metadata["action_horizon"], example_action.shape[-1]),
        )
        if not FLAGS.shadow_rpc:
            checkpoint_manager.close()
            wandb.finish()
            return

    if FLAGS.shadow_rpc:
        from single_franka.shadow import run as shadow
        try:
            shadow(agent, FLAGS.config_task, host=FLAGS.client_host, port=FLAGS.client_port,
                   output=os.path.join(log_dir, "shadow_validation.json"))
        finally:
            checkpoint_manager.close()
            wandb.finish()
        return

    # The env is created only now: EnvClientWrapper blocks until the rollout client
    # dials in, and the agent build above is the slow part.
    train_env_creation_request = {
        "example_action": example_action,
        "env_usage": "train",
        "video_dir": train_video_dir,
    }
    control_contract = getattr(FLAGS.config_task, "control_contract", None)
    if control_contract is not None:
        train_env_creation_request["contract"] = control_contract.to_dict()
    deferred_reward_protocol = getattr(FLAGS.config_task, "deferred_reward_protocol", None)
    if deferred_reward_protocol is not None:
        train_env_creation_request["deferred_reward_protocol"] = deferred_reward_protocol
    if external_actor:
        train_env_creation_request["external_actor_protocol"] = 1
    logging.info("Creating environment...")
    env = EnvClientWrapper(
        env_creation_request=train_env_creation_request,
        host=FLAGS.client_host,
        port=FLAGS.client_port,
        strict_rpc=getattr(FLAGS.config_task, "strict_rpc", False),
    )
    policy_version = [int(resuming and (_schedule is None or _schedule.completed > 0))]
    if external_actor:
        from single_franka.policy_transfer import send_policy
        import json
        actor_settings = json.loads(json.dumps(FLAGS.config.to_dict()))
        actor_settings.update(critic_camera_keys=list(critic_camera_keys),
                              edit_action_xyzg=FLAGS.config_task.edit_action_xyzg)
        policy_fingerprints = {}
        def publish_local_policy(current, version):
            with phase("local_actor_weight_transfer", version=version):
                result = send_policy(env.client._call_operation, current, version=version,
                    contract=control_contract.to_dict(), settings=actor_settings, run_id=FLAGS.run_name,
                    fingerprints=policy_fingerprints)
            logging.info("LOCAL_ACTOR_POLICY_READY: %s", result)
        publish_local_policy(agent, policy_version[0])
    logging.info(f"Created training environment {env.env_id}")

    episode_log = EpisodeState()
    training_log = TrainingStats(
        ep_count=replay_buffer.count_episodes_chronological() if resuming else 0,
    )
    if resuming:
        logging.info("Resuming: ep_count set to %d (episodes in replay buffer).", training_log.ep_count)

    # Guards the replay buffer: the update thread samples while the loop inserts.
    buffer_lock = threading.Lock()

    batch_processor.on_episode_start()
    timer = Timer()

    # --- Async update thread setup ---
    # Actor (main thread) samples on device[0] (the pi0.5 agent's infer_device), learner
    # (background thread) updates on device[1:]. Params published via atomic reference swap.
    _published = [None]
    _publish_lock = threading.Lock()
    _publish_condition = threading.Condition(_publish_lock)
    if _schedule is not None:
        _schedule.condition = _publish_condition
    _env_step = [start_step]
    _stop_event = threading.Event()
    _can_update = threading.Event()
    _episode_done = threading.Event()
    _update_count = [_schedule.completed if _schedule is not None else 0]
    _update_error = [None]
    _checkpoints = CheckpointRequests(_publish_condition)
    _learner_initial = [agent] if external_actor else []
    if external_actor:
        agent = None

    def _save_from_update_thread(_manager, _agent, step):
        """Checkpoints hold the learner's train states, which only the update thread has."""
        schedule_metadata = (
            {"update_schedule": _schedule.checkpoint_metadata()}
            if _schedule is not None else None
        )
        save_kwargs = {"custom_metadata": schedule_metadata} if schedule_metadata else {}
        if not _can_update.is_set():
            with phase("checkpoint_save_commit", env_step=step):
                saved = save_checkpoint(checkpoint_manager,
                    _learner_initial[0] if external_actor else agent, step, **save_kwargs)
                checkpoint_manager.wait_until_finished()
            if saved is not True or step not in tuple(checkpoint_manager.all_steps()):
                raise RuntimeError(f"checkpoint manager did not commit step {step}")
            if _schedule is not None:
                _schedule.save(checkpoint_dir_path / str(step))
            return
        _checkpoints.save(step)

    # Runs main-actor inference in the background while the robot executes the last `delay` actions.
    sampler = None if external_actor else AsyncChunkSampler(
        _actor_agent, delay=FLAGS.delay, replan_steps=FLAGS.replan_steps,
        sim_latency_ms=FLAGS.sim_latency, timer=timer,
    )
    # Buffer inserts, NFS buffer saves, wandb logs (both threads) and checkpoints queue here and flush at episode end.
    sink = EpisodeSink(
        batch_processor, buffer_lock, checkpoint_manager, checkpoint_dir_path, _save_from_update_thread,
        save_buffer=FLAGS.checkpoint_buffer, checkpoint_model=FLAGS.checkpoint_model,
        checkpoint_interval=FLAGS.checkpoint_interval, start_step=start_step,
        checkpoint_episode_interval=FLAGS.checkpoint_episode_interval,
    )
    # env.reset() runs in the background so the episode-end bookkeeping overlaps the robot homing.
    reset_executor = ThreadPoolExecutor(max_workers=1)

    def _update_worker():
        combine_rng = jax.random.PRNGKey(FLAGS.seed + 100)
        # The learner never needs an inference cache.  Keeping the cache here
        # would retain a full extra copy while the actor is using its own copy.
        learner_agent = (_learner_initial[0] if external_actor else agent).replace(_infer_cache=None)
        bounded_expo_cache = FLAGS.config.model_cls == "EXPOLearner"
        last_episode_time = time.time()
        update_time = deque(maxlen=10)
        waiting_reason = None

        def save_learner(step):
            schedule_metadata = (
                {"update_schedule": _schedule.checkpoint_metadata()}
                if _schedule is not None else None
            )
            save_kwargs = {"custom_metadata": schedule_metadata} if schedule_metadata else {}
            with phase("checkpoint_save_commit", env_step=step):
                saved = save_checkpoint(checkpoint_manager, learner_agent, step, **save_kwargs)
                checkpoint_manager.wait_until_finished()
            if saved is not True or step not in tuple(checkpoint_manager.all_steps()):
                raise RuntimeError(f"checkpoint manager did not commit step {step}")
            if _schedule is not None:
                _schedule.save(checkpoint_dir_path / str(step))

        _can_update.wait()
        if external_actor:
            _learner_initial.clear()
        while not _stop_event.is_set():
            try:
                _checkpoints.service(save_learner)
                if _schedule is not None:
                    wait_with_checkpoints(
                        _publish_condition, lambda: not _schedule.runnable(),
                        _stop_event.is_set, _checkpoints, save_learner,
                    )
                    if _stop_event.is_set():
                        break
                update_index = _update_count[0] + 1
                with phase("batch_fetch_and_device_ready", update=update_index):
                    with buffer_lock:
                        reason = batch_processor.update_blocked_reason()
                        batch_data = None if reason else batch_processor.next_batch(combine_rng)
                    if timing_recorder is not None and batch_data is not None:
                        jax.block_until_ready(batch_data)
                if reason:
                    if _schedule is not None:
                        _schedule.pause()
                    if reason != waiting_reason:
                        logging.info("Updates waiting for %s; continue collecting real episodes.", reason)
                        sink.record_log(_env_step[0], {"training/waiting_for_" + reason: 1})
                    waiting_reason = reason
                    _stop_event.wait(0.25)
                    continue
                if waiting_reason is not None:
                    sink.record_log(_env_step[0], {"training/waiting_for_" + waiting_reason: 0})
                    waiting_reason = None
                if _schedule is None and FLAGS.ep_timeout_secs > 0 and time.time() - last_episode_time > FLAGS.ep_timeout_secs:
                    logging.info("No episode finished for %.1fs, pausing updates.", FLAGS.ep_timeout_secs)
                    sink.record_log(_env_step[0], {"training/update_paused": 1})
                    wait_with_checkpoints(
                        _publish_condition, lambda: not _episode_done.is_set(),
                        _stop_event.is_set, _checkpoints, save_learner,
                    )
                    if _stop_event.is_set():
                        break
                    _episode_done.clear()
                    last_episode_time = time.time()
                    logging.info("Episode signal received, resuming updates.")
                    sink.record_log(_env_step[0], {"training/update_paused": 0})

                if _episode_done.is_set():
                    _episode_done.clear()
                    last_episode_time = time.time()

                batch, actor_batch, combine_rng = batch_data
                with phase("batch_statistics", update=update_index):
                    batch_info = get_batch_info(batch)
                actor_batch_info = dict(getattr(batch_processor, "actor_batch_info", {}))
                if timing_recorder is not None:
                    timing_recorder.record("batch_selection", "vla", update=update_index,
                                           **actor_batch_info)

                if _schedule is not None:
                    _schedule.begin()
                t0 = time.time()
                learner_agent = learner_agent.replace(
                    rng=jax.device_put(learner_agent.rng, replicated_sharding)
                )
                if bounded_expo_cache:
                    timing_kwargs = (
                        dict(timing=timing_recorder, update_index=update_index)
                        if timing_recorder is not None else {}
                    )
                    with phase("learner_total", update=update_index):
                        learner_agent, update_info = learner_agent.update(
                            learner_agent, batch, FLAGS.utd_ratio, actor_batch,
                            cache_infer=False, **timing_kwargs,
                        )
                else:
                    # Keep the existing contract for the other learners;
                    # only EXPOLearner has the opt-out needed by this cache
                    # handoff fix.
                    learner_agent, update_info = learner_agent.update(
                        learner_agent, batch, FLAGS.utd_ratio, actor_batch
                    )

                publish_wait_start = time.monotonic()
                if _schedule is None or not _schedule.pending:
                    if _schedule is None:
                        wait_with_checkpoints(
                            _publish_condition, lambda: _published[0] is not None,
                            _stop_event.is_set, _checkpoints, save_learner,
                        )
                    else:
                        # Completed episode budgets publish once; release an older
                        # pending cache before allocating its replacement.
                        with _publish_condition:
                            _published[0] = None
                    if _stop_event.is_set():
                        break
                    with phase("publish_inference_weights", update=update_index):
                        published_agent = (
                            learner_agent.cache_infer_params()
                            if bounded_expo_cache and not external_actor else learner_agent
                        )
                    learner_agent = published_agent.replace(_infer_cache=None)
                    with _publish_condition:
                        _published[0] = published_agent if external_actor else published_agent._infer_cache
                        _publish_condition.notify_all()
                    del published_agent
                publish_wait_s = time.monotonic() - publish_wait_start

                update_time.append(time.time() - t0)
                _update_count[0] += 1
                if timing_recorder is not None:
                    update_info = jax.device_get(update_info)
                    timing_recorder.record("update_complete", "learner", update=_update_count[0],
                                           env_step=_env_step[0],
                                           pending=_schedule.pending if _schedule else None,
                                           device_memory={str(d): {
                                               k: v for k, v in (d.memory_stats() or {}).items()
                                               if k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit")
                                           } for d in update_devices})
                log_dict = {f"training/{k}": v for k, v in update_info.items()}
                log_dict["batch_info"] = batch_info
                log_dict.update({"training/" + k: v for k, v in actor_batch_info.items()})
                log_dict["training/num_updates"] = _update_count[0]
                log_dict["training/publish_wait_ms"] = publish_wait_s * 1000
                if _update_count[0] % 10 == 0 and len(update_time) == update_time.maxlen:
                    log_dict["training/update_time_avg_ms"] = float(np.mean(update_time)) * 1000.0
                sink.record_log(_env_step[0], log_dict)
                if _schedule is not None:
                    _schedule.finish()

                _checkpoints.service(save_learner)
            except Exception as exc:
                _update_error[0] = exc
                logging.exception("Update thread crashed at update %d", _update_count[0])
                _stop_event.set()
                _episode_done.set()
                with _publish_condition:
                    _publish_condition.notify_all()
                break
        _checkpoints.close()
        if _schedule is not None:
            _schedule.close()
        logging.info("Update thread exiting (updates=%d).", _update_count[0])

    _update_thread = threading.Thread(target=_update_worker, daemon=True)
    _update_thread.start()

    if resuming and replay_buffer._size >= FLAGS.batch_size:
        _can_update.set()
        logging.info("Resuming: replay buffer already warm, update thread starting immediately.")

    dt = 1.0 / FLAGS.config_task.control_hz
    done = False
    last_control_start = time.time()
    # example_action describes shape; never dispatch a dummy absolute target.
    action_plan = deque()
    action_type = "policy"
    first_step_of_episode = True
    rtc_total_steps = 0

    def sample_local_rtc(observation):
        nonlocal _actor_agent
        check_update_error()
        if external_actor:
            raise RuntimeError("external actor must never request server rollout inference")
        with _publish_condition:
            cache = _published[0]
            _published[0] = None
            _publish_condition.notify_all()
        if cache is not None:
            _actor_agent = _actor_agent.replace(_infer_cache=cache)
        actions, _actor_agent, _ = _actor_agent.sample_actions(dict(observation), only_base_actions=_update_count[0] == 0)
        return np.asarray(jax.device_get(actions))

    def check_update_error():
        if _update_error[0] is not None:
            raise RuntimeError("EXPO update worker failed; stop rollout") from _update_error[0]

    try:
        if resuming and _schedule is not None and _schedule.pending:
            with buffer_lock:
                ready = batch_processor.update_blocked_reason() is None
            _schedule.set_ready(ready)
            if ready:
                _can_update.set()
            with phase("restored_updates_total", env_step=start_step, pending=_schedule.pending):
                _schedule.wait(check_update_error)
            if external_actor:
                with _publish_condition:
                    current = _published[0]
                    _published[0] = None
                    _publish_condition.notify_all()
                if current is not None:
                    policy_version[0] += 1
                    publish_local_policy(current, policy_version[0])
                    del current
        env.reset()
        for i in tqdm.tqdm(
            range(start_step, FLAGS.max_steps + 1), smoothing=0.1, disable=not FLAGS.tqdm
        ):
            if _update_error[0] is not None:
                raise RuntimeError("EXPO update worker failed; stop rollout") from _update_error[0]
            step_metrics = {}
            if local_rtc:
                from single_franka.rtc_rollout import collect_episode
                task_reward = getattr(FLAGS.config_task, "task_reward", None)
                episode = collect_episode(
                    env.client,
                    env.env_id,
                    sample_local_rtc,
                    max_steps=getattr(FLAGS.config_task, "max_episode_steps", FLAGS.config_task.auto_reset_steps),
                    task_reward=task_reward,
                    # Keep this branch independently executable for the RTC
                    # branch tests; in the live main() scope the callback is
                    # present and propagates update-thread failures.
                    check_error=locals().get("check_update_error"),
                    control_contract=getattr(FLAGS.config_task, "control_contract", None),
                )
                if episode.get("discarded"):
                    logging.warning("RTC episode %s excluded from replay: %s; awaiting manual preparation.", episode["episode_id"], episode["reason"])
                    aborted = episode.get("aborted", False)
                    sink.record_log(start_step + rtc_total_steps, {"rollout/aborted_episode" if aborted else "reward/unknown_episode": 1})
                    confirmation = env.client._call_operation("rtc_abort_ack" if aborted else "rtc_discard_ack", dict(env_id=env.env_id, episode_id=episode["episode_id"]))
                    if aborted and (confirmation.get("accepted") is not True or confirmation.get("stop_confirmed") is not True):
                        raise RuntimeError("failed RTC episode stop was not confirmed")
                    episode_log.reset()
                    env.reset()
                    continue
                motion_metrics = {}
                motion_settings = getattr(FLAGS.config_task, "motion_reward", None)
                if motion_settings is not None:
                    from single_franka.motion_reward import apply_motion_reward
                    episode["transitions"], motion_metrics = apply_motion_reward(
                        episode["transitions"], motion_settings
                    )
                for row in episode["transitions"]:
                    rtc_total_steps += 1
                    sink.record_transition(start_step + rtc_total_steps, row)
                extra_return = sink.apply_reward_events(
                    episode["reward_events"], FLAGS.config_task.milestone_rewards,
                    minimum_probability=task_reward.minimum_probability if task_reward is not None else None,
                    probability_weighted=task_reward.probability_weighted if task_reward is not None else True,
                ) if episode["reward_events"] else 0.0
                episode_log.ep_return = sum(t["rewards"] for t in episode["transitions"])
                episode_log.ep_len = len(episode["transitions"])
                human_steps = sum(bool(row.get("is_hil")) for row in episode["transitions"])
                episode_log.policy_steps = sum(row.get("action_metadata", {}).get("control_source", "policy") == "policy" for row in episode["transitions"])
                episode_log.human_steps = human_steps
                episode_log.had_intervention = episode["human_assisted"]
                insert_started = time.monotonic()
                with phase("replay_insert", episode=training_log.ep_count + 1):
                    sink.flush_transitions()
                insert_s = time.monotonic() - insert_started
                with buffer_lock:
                    batch_processor.on_episode_done(episode["success"])
                _episode_done.set()
                rtc_metrics = {"reward/milestone_return": extra_return, **motion_metrics}
                rtc_metrics["timing/replay_insert_s"] = insert_s
                rtc_metrics.update({"timing/" + key: value for key, value in episode.get("transfer_timing", {}).items()})
                logging.info("RTC replay insert: steps=%d lock+insert=%.3fs", len(episode["transitions"]), insert_s)
                rtc_metrics.update({
                    "reward/" + name: sum(e["reward"] for e in episode["reward_events"] if e["event_id"] == name)
                    for name in FLAGS.config_task.milestone_rewards
                })
                rtc_metrics["reward/terminal"] = episode["transitions"][-1].get("action_metadata", {}).get("reward_provenance", {}).get("terminal_reward", float(episode["success"]))
                assisted = episode["human_assisted"]
                rtc_metrics.update({"intervention/human_assisted": int(assisted), "intervention/human_steps": human_steps})
                rtc_metrics["intervention/assisted_success" if assisted else "intervention/policy_only_success"] = int(episode["success"])
                rtc_metrics.update({"local_control/" + key: value for key, value in episode["control_timing"].items() if value is not None})
                training_log.on_episode_done(episode_log, episode["success"], rtc_metrics)
                sink.record_log(start_step + rtc_total_steps, rtc_metrics)
                episode_log.reset()
                if _schedule is not None:
                    with phase("replay_disk_and_logs", env_step=start_step + rtc_total_steps):
                        sink.flush_all()
                    with buffer_lock:
                        ready = batch_processor.update_blocked_reason() is None
                    _env_step[0] = start_step + rtc_total_steps
                    previous_completed = _schedule.completed
                    earned = _schedule.add_episode(len(episode["transitions"]), ready=ready)
                    wait_for_updates = bool(earned or _schedule.pending or _schedule.active)
                    collection_progress = {}
                    if _schedule.updates_per_batch:
                        episodes_in_batch = _schedule.accepted_episodes % _schedule.episodes_per_batch
                        collection_progress = dict(
                            accepted_episodes=_schedule.accepted_episodes,
                            episodes_per_batch=_schedule.episodes_per_batch,
                            episodes_in_batch=episodes_in_batch,
                            updates_per_batch=_schedule.updates_per_batch,
                        )
                        if earned:
                            logging.info("Collection batch complete: accepted=%d; released=%d learner updates; data_ready=%s",
                                         _schedule.accepted_episodes, earned, ready)
                        elif not wait_for_updates:
                            logging.info("Collection progress: %d/%d accepted episodes; %d more before training. "
                                         "No learner update this episode; replay data is saved; checkpoints follow their separate interval.",
                                         episodes_in_batch, _schedule.episodes_per_batch,
                                         _schedule.episodes_per_batch - episodes_in_batch)
                    if ready:
                        _can_update.set()
                    if timing_recorder:
                        timing_recorder.record("budget", "episode_updates", env_step=_env_step[0],
                                               earned=earned, pending=_schedule.pending, **collection_progress)
                    update_started = time.monotonic()
                    with (phase("episode_updates_total", env_step=_env_step[0], earned=earned)
                          if wait_for_updates else nullcontext()):
                        _schedule.wait(check_update_error)
                    schedule_metrics = _schedule.snapshot()
                    logging.info("Episode learner budget: earned=%d state=%s wait=%.3fs", earned, schedule_metrics, time.monotonic() - update_started)
                    if _schedule.updates_per_batch:
                        logging.info("Collection batch: accepted=%d, next_batch=%d/%d episodes, updates_this_boundary=%d",
                                     schedule_metrics["accepted_episodes"], schedule_metrics["episodes_in_batch"],
                                     _schedule.episodes_per_batch, schedule_metrics["completed"] - previous_completed)
                    sink.record_log(start_step + rtc_total_steps, {
                        "timing/episode_updates_s": time.monotonic() - update_started,
                        "training/episode_earned_calls": earned,
                        "training/episode_update_calls": schedule_metrics["completed"] - previous_completed,
                        "training/pending_update_calls": schedule_metrics["pending"],
                        "training/completed_update_calls": schedule_metrics["completed"],
                        "training/collection_episodes_in_batch": schedule_metrics.get("episodes_in_batch", 0),
                        "training/collection_accepted_episodes": schedule_metrics.get("accepted_episodes", 0),
                    })
                if external_actor:
                    with _publish_condition:
                        current = _published[0]
                        _published[0] = None
                        _publish_condition.notify_all()
                    if current is not None:
                        policy_version[0] += 1
                        publish_local_policy(current, policy_version[0])
                        del current
                sink.flush_episode(start_step + rtc_total_steps, _actor_agent,
                                   accepted_episodes=_schedule.accepted_episodes
                                   if _schedule is not None and _schedule.updates_per_batch else None)
                env.client._call_operation("rtc_ack", dict(env_id=env.env_id, episode_id=episode["episode_id"]))
                if _schedule is None and not _can_update.is_set() and replay_buffer._size >= FLAGS.batch_size:
                    _can_update.set()
                if start_step + rtc_total_steps >= FLAGS.max_steps:
                    break
                with buffer_lock:
                    batch_processor.on_episode_start()
                _env_step[0] = start_step + rtc_total_steps
                env.reset()
                continue
            timer.reset()
            timer.tick("loop_time")
            timer.tick("total")
            _env_step[0] = i

            # Pick up the learner's newest params; an in-flight chunk keeps the ones it started with.
            with _publish_condition:
                new_cache = _published[0]
                _published[0] = None
                _publish_condition.notify_all()
            if new_cache is not None:
                _actor_agent = _actor_agent.replace(_infer_cache=new_cache)

            with timer.context("obs"):
                observation = env.get_observation()

            # Observation history for the replan_steps < delay fallback (no-op otherwise).
            sampler.observe(observation)
            with timer.context("info"):
                done, success, reward, mask = env.get_info_for_step()
            sink.label_last(reward, mask, done)  # outcome of the previous action
            reward_events = env.pop_reward_events()
            if reward_events:
                if not done:
                    raise ValueError("reward events are only valid at episode end")
                extra_return = sink.apply_reward_events(reward_events, getattr(FLAGS.config_task, "milestone_rewards", {}))
                episode_log.ep_return += extra_return
                step_metrics["reward/milestone_return"] = extra_return
                step_metrics["reward/milestone_count"] = len(reward_events)

            log_timing = not done and not first_step_of_episode
            first_step_of_episode = done
            if done:
                episode_log.ep_return += reward
                timer.tock("total")
                timer.tick("post_step")
                # Reset starts now; the bookkeeping below runs while the robot homes.
                pending_reset = reset_executor.submit(env.reset)
                sink.flush_transitions()
                with buffer_lock:
                    batch_processor.on_episode_done(success)
                _episode_done.set()
                last_control_start = None
                sampler.on_episode_end()

                training_log.on_episode_done(episode_log, success, step_metrics)
                episode_log.reset()
                with buffer_lock:
                    batch_processor.on_episode_start()

                # Drain queued inserts, NFS saves and logs; interval checkpoint if due.
                sink.flush_episode(i, _actor_agent)

                # Updates start once a batch fits; compiling is slow, so do not wait for more episodes.
                if _schedule is None and not _can_update.is_set() and replay_buffer._size >= FLAGS.batch_size:
                    _can_update.set()
                    logging.info("Replay buffer ready (ep_count=%d), starting update thread.", training_log.ep_count)

                pending_reset.result()  # re-raises reset failures on the main thread
                env.pop_network_ms()  # discard the reset round-trip so it doesn't inflate the next step
                done = False
                action_type = "policy"
                action_plan.clear()

            else:
                # Start the next chunk's inference once exactly `delay` actions remain in the plan.
                sampler.launch(_actor_agent, observation, len(action_plan), action_type)

                with timer.context("plan"):
                    # Skip model inference while human is controlling.
                    if not action_plan and action_type != "human":
                        sample_start = time.time()
                        if getattr(FLAGS.config_task, "only_base_until_first_update", False) and _update_count[0] == 0:
                            action_chunk, _actor_agent, sample_info = _actor_agent.sample_actions(observation, only_base_actions=True)
                        else:
                            action_chunk, _actor_agent, sample_info = sampler.sample(_actor_agent, observation, step_metrics)
                        episode_log.sample_info_history.append(sample_info)
                        action_chunk = np.asarray(jax.device_get(action_chunk[:FLAGS.replan_steps]))
                        training_log.record_sample_time(time.time() - sample_start, step_metrics)
                        action_plan.extend(action_chunk)
                        # Re-check with the refilled plan (covers delay == replan_steps).
                        sampler.launch(_actor_agent, observation, len(action_plan), action_type)
                    else:
                        episode_log.sample_info_history.append(
                            episode_log.sample_info_history[-1] if episode_log.sample_info_history else None
                        )

                # Pacing is anchored to the previous step's dispatch time, not its return, so latency does not accumulate.
                sleep_left = 0.0 if last_control_start is None else dt - (time.time() - last_control_start)
                step_metrics["timing/sleep_left_ms"] = sleep_left * 1000.0
                with timer.context("wait"):
                    if sleep_left > 0:
                        time.sleep(sleep_left)

                has_action = bool(action_plan)
                if not has_action and FLAGS.config_task.env_type == "dual_ur":
                    raise RuntimeError("Dual UR has no action plan; refusing a dummy target")
                action = action_plan.popleft() if has_action else np.zeros_like(example_action.squeeze())

                with timer.context("act"):
                    last_control_start = time.time()
                    real_action, action_type = env.step(action.tolist())

                # Wire time of this step's env RPCs, as measured by the client wrapper.
                step_metrics["timing/network_ms"] = env.pop_network_ms()
                timer.tock("total")
                timer.tick("post_step")
                episode_log.record_step(observation, len(action_plan), action_type, real_action, reward)

                # A human override discards the plan and any in-flight inference.
                if action_type == "human":
                    action_plan.clear()
                    sampler.on_human_takeover()

                if (has_action or action_type == "human") and not done:
                    transition = dict(
                        observations=observation,
                        actions=real_action,
                        is_hil=(action_type == "human"),
                    )
                    # Queued only; the buffer insert happens at episode end.
                    sink.record_transition(i, transition)

            timer.tock("post_step")
            timer.tock("loop_time")
            step_metrics.update({f"timing/{k}_ms": v for k, v in timer.get_times_ms().items()})

            if not log_timing:
                step_metrics = {k: v for k, v in step_metrics.items()
                                if not k.startswith("timing/")}
            training_log.maybe_add_success_rate(i, step_metrics)
            sink.record_log(i, step_metrics)

        sink.flush_all()

        if FLAGS.checkpoint_model:
            final_checkpoint_step = start_step + rtc_total_steps if local_rtc else FLAGS.max_steps
            already_saved = (local_rtc and _schedule is not None
                             and final_checkpoint_step in tuple(checkpoint_manager.all_steps()))
            if not already_saved:
                _save_from_update_thread(checkpoint_manager, _actor_agent, final_checkpoint_step)
        _stop_event.set()
        with _publish_condition:
            _publish_condition.notify_all()
        _can_update.set()
        _episode_done.set()
        _update_thread.join()

        if FLAGS.checkpoint_model:
            logging.info("Waiting for checkpoint manager to finish")
            checkpoint_manager.wait_until_finished()
    finally:
        # Closing the link triggers the client's hold/close even after inference,
        # update, reset, or keyboard errors. Stop update waiters before cleanup.
        _stop_event.set()
        with _publish_condition:
            _publish_condition.notify_all()
        _can_update.set()
        _episode_done.set()
        if _update_thread.is_alive():
            _update_thread.join(timeout=10)
        env.client.close()
        if sampler is not None:
            sampler.close()
        reset_executor.shutdown(wait=False, cancel_futures=True)



if __name__ == "__main__":
    app.run(main)

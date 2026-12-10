"""Validate LoRA updates on recorded replay, without connecting to a robot.

Run through the normal RTC launcher with --offline_smoke_steps and set
EXPO_VALIDATION_BUFFER to an existing successful replay directory.
"""

import json
import logging
import os
from pathlib import Path
import runpy

import cloudpickle
from flax import traverse_util
import jax
import numpy as np

from expo_ft.utils.learner_timing import LearnerTiming
from scripts.lemon import validate_update


def probes(agent):
    config = agent.actor.train_config
    flat = traverse_util.flatten_dict(agent.actor_train_state.params.to_pure_dict(), sep="/")
    trainable = traverse_util.flatten_dict(
        agent.actor_train_state.params.filter(config.trainable_filter).to_pure_dict(), sep="/"
    )
    groups = {k: [] for k in ("vlm_lora", "expert_lora", "siglip", "projections", "frozen_llm")}
    for path, value in flat.items():
        if "lora" in path:
            group = "expert_lora" if "_1/" in path else "vlm_lora"
        elif "/img/" in path:
            group = "siglip"
        elif "/llm/" in path and path not in trainable:
            group = "frozen_llm"
        elif "/llm/" not in path:
            group = "projections"
        else:
            raise AssertionError("unexpected trainable base LLM parameter: " + path)
        # Probe a local shard, never gather a full frozen matrix onto one GPU.
        groups[group].append(validate_update.global_prefix_probe(value, limit=8))
    assert all(groups.values()), {k: len(v) for k, v in groups.items()}
    return {k: np.concatenate(v) for k, v in groups.items()}


def validate(agent, processor, observation, *, steps, utd_ratio, replicated_sharding,
             output, expected_action_shape, **kwargs):
    if steps < 2:
        raise ValueError("at least two updates are needed to cover the learning-rate warmup")
    output = Path(output)
    seeded = os.environ.get("EXPO_VALIDATE_SEEDED_REPLAY") == "1"
    source = Path(os.environ.get("EXPO_VALIDATION_BUFFER", "."))
    if not seeded and not source.is_dir():
        raise ValueError("EXPO_VALIDATION_BUFFER must name an existing recorded replay")
    timing = LearnerTiming(output.parent / "phase_timing.jsonl", mode="staged")
    report = dict(status="running", robot_connected=False, checkpoint_saved=False,
                  runtime=validate_update.runtime_info(), source=str(source),
                  batch_size=processor.batch_size, utd_ratio=utd_ratio, updates=[])
    report["synthetic_seeded_replay"] = seeded
    report["external_learner_only"] = os.environ.get("EXPO_VALIDATE_LEARNER_ONLY") == "1"
    readiness_scenarios = os.environ.get("EXPO_VALIDATE_VLA_READINESS") == "1"
    if readiness_scenarios:
        if steps < 3 or processor.vla_expert_pool is None or not processor.vla_autonomous_only:
            raise ValueError("readiness validation requires >=3 steps, experts, and autonomous-only VLA")
        report["synthetic_eligibility_scenarios_on_real_replay"] = True

    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    try:
        replay = processor.replay_buffer
        if not seeded:
            replay.clear()
        files = [] if seeded else sorted(source.glob("*.pkl"))
        with timing.span("recorded_replay_load", files=len(files)):
            for path in files:
                with path.open("rb") as stream:
                    replay.insert(cloudpickle.load(stream))
            replay.restore_success_marks()
        if processor.update_blocked_reason() is not None:
            raise ValueError("recorded replay has no eligible successful windows")
        report["source_transitions"] = len(replay)
        report["before"] = validate_update.counters(agent)
        before = probes(agent)
        rng = jax.device_put(jax.random.PRNGKey(100), replicated_sharding)
        agent = agent.replace(_infer_cache=None)
        expert_pool = processor.vla_expert_pool
        vla_updates = 0
        for i in range(steps):
            if readiness_scenarios:
                # Controlled eligibility labels exist only in this in-memory
                # diagnostic. Never rewrite recorded source transitions.
                autonomous = i >= 2
                replay.dataset_dict["episode_human_assisted"][:replay._size] = int(not autonomous)
                replay.dataset_dict["vla_eligible"][:replay._size] = autonomous
                replay.dataset_dict["is_hil"][:replay._size] = False
                replay.restore_success_marks()
                processor.vla_expert_pool = None if i == 0 else expert_pool
            with timing.span("batch_fetch_and_device_ready", update=i + 1):
                batch, actor_batch, rng = processor.next_batch(rng)
                jax.block_until_ready((batch, actor_batch, rng))
            if actor_batch is None and not readiness_scenarios:
                raise ValueError("missing successful VLA batch")
            batch_info = dict(processor.actor_batch_info)
            if readiness_scenarios:
                assert batch_info["vla_batch_mode"] == (
                    "no_success_data" if i == 0 else "no_online_success" if i == 1 else "mixed")
                assert batch_info["vla_expert_samples"] == (0 if i < 2 else 16)
                assert batch_info["vla_online_success_samples"] == (0 if i < 2 else 48)
            with timing.span("learner_total", update=i + 1):
                agent = agent.replace(rng=jax.device_put(agent.rng, replicated_sharding))
                agent, metrics = agent.update(
                    agent, batch, utd_ratio, actor_batch, cache_infer=False,
                    timing=timing, update_index=i + 1,
                )
            values = {k: float(np.asarray(v)) for k, v in jax.device_get(metrics).items()
                      if np.asarray(v).size == 1}
            if not all(np.isfinite(v) for v in values.values()):
                raise ValueError("non-finite update metrics")
            if values["critic_grad_norm"] <= 0 or (actor_batch is not None and values["actor_grad_norm"] <= 0):
                raise ValueError("zero actor/critic gradients")
            vla_updates += int(actor_batch is not None)
            assert int(values["vla_updated"]) == int(actor_batch is not None)
            if readiness_scenarios and i < 2:
                skipped = probes(agent)
                assert all(np.array_equal(before[k], skipped[k]) for k in before)
            counts = validate_update.counters(agent)
            assert counts['pi05'] - report['before']['pi05'] == vla_updates
            report["updates"].append(dict(update=i + 1, metrics=values,
                                          batch_selection=batch_info, counters=counts))
            save()
            logging.info("LORA_VALIDATION update %d/%d complete", i + 1, steps)
        after = probes(agent)
        report["parameter_probe_max_abs_change"] = {
            k: float(np.max(np.abs(after[k] - before[k]))) for k in before
        }
        changes = report["parameter_probe_max_abs_change"]
        assert changes["frozen_llm"] == 0, changes
        assert all(v > 0 for k, v in changes.items() if k != "frozen_llm"), changes
        report["after"] = validate_update.counters(agent)
        report["vla_updates"] = vla_updates
        for key, count in report["after"].items():
            expected = steps * utd_ratio if key in ("critic", "encoder") else vla_updates if key == "pi05" else steps
            assert count - report["before"][key] == expected
        with timing.span("publish_inference_weights", update=steps):
            agent = agent.cache_infer_params()
        with timing.span("post_update_inference", update=steps):
            actions, agent, _ = agent.sample_actions(dict(observation))
            actions = np.asarray(jax.device_get(actions))
        assert actions.shape == tuple(expected_action_shape) and np.isfinite(actions).all()
        report.update(status="passed", post_update_action_shape=list(actions.shape))
        save()
        logging.info("LORA_VALIDATION_PASSED: %s", output)
        return agent
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        save()
        raise


if __name__ == "__main__":
    validate_update.run = validate
    if os.environ.get("EXPO_VALIDATE_LEARNER_ONLY") == "1":
        from single_franka import validate_distributed
        validate_distributed.run = validate
    runpy.run_path("train_pi_robo_async.py", run_name="__main__")

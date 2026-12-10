"""Fixed base-VLA evaluation through the existing local RTC transport."""

import json
import logging
from pathlib import Path

import jax
import numpy as np

from expo_ft.env.env_client import EnvClient
from single_franka.rtc_rollout import collect_episode


class VlaOnlyPolicy:
    def __init__(self, actor, train_state, *, seed, action_dim, resize_size):
        from expo_ft.agents.vla.inference_state import inference_state

        self.actor = actor
        actor.action_dim = action_dim
        self.action_dim = action_dim
        self.resize_size = resize_size
        self.state = jax.device_put(inference_state(train_state), actor.infer_sharding)
        jax.block_until_ready(self.state)
        self.rng = jax.device_put(jax.random.PRNGKey(seed), actor.infer_sharding)

    def __call__(self, observation):
        inputs = self.actor.process_raw_inputs(observation, self.action_dim, self.resize_size)
        key, self.rng = jax.random.split(self.rng)
        actions, _ = self.actor.sample_actions(
            inputs, train_state=self.state, rng=key, train=False, num_samples=1,
        )
        output_kwargs = {}
        if getattr(self.actor.train_config.data, "delta_action_mask", ()):
            output_kwargs["reference_state"] = observation["observation/state"]
        actions = self.actor.process_transformed_outputs(actions, **output_kwargs)
        result = np.asarray(jax.device_get(actions[0]), dtype=np.float32)
        if result.shape != (50, self.action_dim) or not np.isfinite(result).all():
            raise ValueError("invalid base VLA action chunk")
        return result


def run(policy, task, *, host, port, episodes, output, dry_run=False):
    if episodes < 1:
        raise ValueError("positive episode count required")
    report = dict(status="running", mode="vla_only", dry_run=dry_run,
                  training_updates=0, online_replay_transitions=0,
                  edit_enabled=False, critic_selection_enabled=False,
                  automatic_home=False, episodes=[])
    path = Path(output)

    def save():
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    if dry_run:
        report["status"] = "passed"
        save()
        logging.info("VLA_ONLY_OFFLINE_PASSED: %s; no robot connection", output)
        return report
    client = EnvClient(host, port, strict_rpc=True)
    try:
        rtc_options = {}
        if getattr(policy, "rtc_guidance_enabled", False):
            rtc_options = dict(rtc_guidance_protocol=1, rtc_inference_budget_s=policy.rtc_inference_budget_s)
        env_id, prompt = client.create_env(dict(
            example_action=np.zeros((1, 7)), env_usage="train",
            contract=task.control_contract.to_dict(),
            deferred_reward_protocol=task.deferred_reward_protocol,
            **rtc_options,
        ))
        if prompt != task.language_instruction:
            raise ValueError("VLA evaluation task instruction mismatch")
        logging.info("VLA_ONLY_READY: %d episode(s), no edit/Q selection/updates; Home stays operator-controlled", episodes)
        for index in range(episodes):
            client.reset(env_id)
            episode = collect_episode(
                client, env_id, policy, max_steps=task.max_episode_steps,
                task_reward=task.task_reward,
            )
            discarded = bool(episode.get("discarded"))
            row = dict(episode=index + 1, episode_id=episode["episode_id"], discarded=discarded)
            if discarded:
                row["reason"] = episode["reason"]
            else:
                row.update(success=bool(episode["success"]),
                           human_assisted=bool(episode["human_assisted"]),
                           steps=len(episode["transitions"]),
                           transfer_timing=episode["transfer_timing"])
            report["episodes"].append(row)
            save()
            client._call_operation("rtc_discard_ack" if discarded else "rtc_ack",
                                   dict(env_id=env_id, episode_id=episode["episode_id"]))
            logging.info("VLA_ONLY_EPISODE: %s", row)
        report["status"] = "completed"
        save()
        return report
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        save()
        raise
    finally:
        client.close()

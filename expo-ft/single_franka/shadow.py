"""One bounded EXPO inference across the real rollout transport, without motion."""

import json
from pathlib import Path
import time

import jax
import numpy as np

from expo_ft.env.env_client import EnvClient


def run(agent, task, *, host, port, output):
    profile = task.control_contract.to_dict()
    profile["mode"] = "shadow"
    client = EnvClient(host, port, strict_rpc=True)
    try:
        env_id, prompt = client.create_env(
            {
                "env_usage": "shadow",
                "example_action": np.zeros((1, 7)),
                "contract": profile,
            }
        )
        if prompt != task.language_instruction:
            raise ValueError("shadow task instruction mismatch")
        client.reset(env_id)
        started = time.monotonic()
        observation = client.get_observation(env_id)
        observation_rpc_s = time.monotonic() - started
        started = time.monotonic()
        sampler = agent.cache_infer_params()
        actions, sampler, metadata = sampler.sample_actions(dict(observation))
        actions = np.asarray(jax.device_get(actions))
        if actions.shape != (50, 7) or not np.isfinite(actions).all():
            raise ValueError("invalid EXPO shadow actions")
        inference_s = time.monotonic() - started
        reply = client._call_operation(
            "shadow_result",
            {
                "env_id": env_id,
                "actions": actions,
                "metadata": {"real_expo_inference": True},
            },
        )
        report = {
            "status": "passed",
            "mode": "shadow",
            "real_expo_inference": True,
            "shape": list(actions.shape),
            "finite": True,
            "observation_rpc_s": observation_rpc_s,
            "inference_s": inference_s,
            "motion_commands_sent": reply["motion_commands_sent"],
            "online_replay_transitions": 0,
            "reward_configured": False,
        }
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        client.close()

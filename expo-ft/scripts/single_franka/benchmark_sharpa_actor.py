"""Warm and measure checkpoint-bound local EXPO inference without a robot."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api

from configs.model.expo_single_franka_sharpa import get_config as settings_config
from configs.task.single_franka_sharpa import get_config as task_config
from single_franka.distributed_policy import DistributedPolicy, network_definitions
from single_franka.policy_transfer import flatten, unflatten
from single_franka.sharpa_rl import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = task_config()
    root = Path(settings_config().pi05_weight_loader_path).parent
    observation = load(args.initialization, task)[0]["observations"]
    policy = DistributedPolicy(root, observation, sharpa=True)
    base = dict(
        flatten(model_api.restore_params(root / "params", restore_type=np.ndarray))
    )
    vla = unflatten(
        {
            path: np.asarray(base[path]).astype(spec.dtype)
            if path in base
            else np.zeros(spec.shape, spec.dtype)
            for path, spec in policy.trainable.items()
        }
    )
    del base
    settings = settings_config().to_dict()
    settings.update(
        critic_camera_keys=list(task.critic_camera_keys), edit_action_xyzg=False
    )
    encoder, editor, critic = network_definitions(settings)
    keys = jax.random.split(jax.random.key(1), 3)
    images, state = jnp.zeros((1, 224, 224, 6)), jnp.zeros((1, 32))
    encoded = jnp.zeros((1, settings["latent_dim_image"]))
    actions = jnp.zeros((1, 8 * 29))
    parameters = dict(
        vla=vla,
        encoder=encoder.init(keys[0], images)["params"],
        editor=editor.init(keys[1], encoded, actions=actions, p=state)["params"],
        critic=critic.init(keys[2], encoded, actions, p=state)["params"],
    )
    result = policy.install(
        parameters, dict(version=0, run_id="offline_benchmark", settings=settings)
    )
    result.update(
        robot_connected=False,
        device=str(jax.devices()[0]),
        rtc_inference_budget_s=policy.rtc_inference_budget_s,
        prefix_max_s=10 / 30,
        action_shape=[50, 29],
        learned_editor=False,
        memory=jax.devices()[0].memory_stats(),
        note="SFT with zero LoRA A/B and random critic/editor; latency only",
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

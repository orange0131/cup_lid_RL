"""No robot. Real frozen params, zero LoRA and shape-matched test heads, never published."""

import time
import json
from pathlib import Path
import tempfile
import subprocess
import sys
from dual.setup import IDENTITY, sha
from dual.replay import REWARD_VERSION
from dual.editor import Actor, expo_path
from dual.model import recipe, FIELDS, PROMPTS, CAMERAS
from dual.setup import LOCAL, RUN
import numpy as np


def main():
    expo_path()
    import jax
    import jax.numpy as jnp
    from single_franka.distributed_policy import (
        DistributedPolicy,
        network_definitions,
        flatten,
        unflatten,
    )
    from openpi.models import model as api
    from deploy.fr3_sharpa_runtime.rtc_stream import RTCTimeline

    ck = (LOCAL / "station/.deployment/checkpoints" / RUN).resolve()
    cfg = recipe(ck).to_dict()
    cfg.update(critic_camera_keys=list(CAMERAS), edit_action_xyzg=False)
    obs = {
        "observation/state": np.zeros(58, np.float32),
        "prompt": PROMPTS[0],
        **{k: np.zeros((224, 224, 3), np.uint8) for k in FIELDS},
    }
    policy = DistributedPolicy(ck, obs, dual=True)
    base = dict(flatten(api.restore_params(ck / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)))
    leaves = {
        k: jnp.zeros(v.shape, v.dtype) if "lora" in k else jnp.asarray(base[k], v.dtype)
        for k, v in policy.trainable.items()
    }
    del base
    encoder, editor, critic = network_definitions(cfg)
    key = jax.random.key(42)
    a, s, z = jnp.zeros((1, 464)), jnp.zeros((1, 58)), jnp.zeros((1, 512))
    values = dict(
        vla=unflatten(leaves),
        encoder=encoder.init(key, jnp.zeros((1, 224, 224, 9)))["params"],
        editor=editor.init(key, z, actions=a, p=s)["params"],
        critic=critic.init(key, z, a, p=s)["params"],
    )
    from safetensors.flax import save_file
    import os

    env = dict(os.environ)
    manifest = dict(settings=cfg, version=1, run_id="test", identity=IDENTITY, reward_version=REWARD_VERSION, vla_step=0)
    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
        file = Path(tmp) / "test.safetensors"
        save_file(dict(flatten(values)), str(file), metadata={"manifest": json.dumps(manifest)})
        env.update(DUAL_WEIGHTS=str(file), DUAL_POLICY=sha(file))
        print("Smoke-only station load. No listeners or device access.")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "deploy.fr3_sharpa_runtime.serve",
                "--enable-train-rtc",
                "--smoke-only",
            ],
            env=env,
            check=True,
        )
    print("EXPO actor warmup", flush=True)
    print(policy.install(values, manifest), flush=True)
    actor = Actor(policy)
    actions = None
    for i in range(5):
        t = time.monotonic()
        ctx = (
            None
            if i < 2
            else RTCTimeline(actions, t, 1).snapshot(
                t, delay_steps=10, schedule="exp", weight=5.0, hard_prefix=True
            )
        )
        prompt = PROMPTS[(0, 0, 1, 2, 0)[i]]
        actions = actor.infer({**obs, "prompt": prompt}, ctx)["actions"]
        assert policy.last_rtc_info["edit_enabled"] == (prompt == PROMPTS[0])
        assert policy.last_rtc_info["policy_version"] == int(prompt == PROMPTS[0])
        print("actor ms", (time.monotonic() - t) * 1000, actions.shape, flush=True)


if __name__ == "__main__":
    main()

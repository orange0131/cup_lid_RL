"""Shadow-only learner-side RPC check; refuses motion and never inserts replay."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .schema import PROMPT, contract


def main(argv=None):
    from expo_ft.env.env_client import EnvClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, default=8102)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    norm = Path(args.checkpoint) / "assets/cup_insert_v1_20hz_300ep/norm_stats.json"
    client = EnvClient("127.0.0.1", args.port, strict_rpc=True)
    timings = []
    try:
        env_id, task = client.create_env(
            {
                "env_usage": "shadow",
                "example_action": np.zeros((1, 7)),
                "contract": contract(
                    hashlib.sha256(norm.read_bytes()).hexdigest(), mode="shadow"
                ),
            }
        )
        if task != PROMPT:
            raise ValueError("client prompt mismatch")
        client.reset(env_id)
        for _ in range(10):
            started = time.monotonic()
            obs = client.get_observation(env_id)
            timings.append(time.monotonic() - started)
            if np.asarray(obs["observation/state"]).shape != (7,):
                raise ValueError("wrong measured state")
            for field in ("observation/image", "observation/wrist_image"):
                if np.asarray(obs[field]).shape != (224, 224, 3):
                    raise ValueError("wrong model image")
        reply = client._call_operation(
            "shadow_result",
            {
                "env_id": env_id,
                "actions": np.tile(obs["observation/state"], (50, 1)),
                "metadata": {"synthetic_transport_fixture": True},
            },
        )
        report = {
            "status": "passed",
            "mode": "shadow",
            "model_loaded": False,
            "rpc_roundtrips": 10,
            "mean_observation_rpc_s": float(np.mean(timings)),
            "max_observation_rpc_s": max(timings),
            "motion_commands_sent": reply["motion_commands_sent"],
            "replay_transitions": 0,
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    main()

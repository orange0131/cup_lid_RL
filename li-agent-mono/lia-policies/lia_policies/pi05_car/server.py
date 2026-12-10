"""Serve model 19999 using the external Pi05 checkout and its checkpoint contract."""

import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path[:0] = [
        str(source),
        str(source / "src"),
        str(source / "packages/openpi-client/src"),
    ]
    import jax
    import numpy as np
    from deploy.fr3_wuji_models.registry import profile
    from deploy.fr3_wuji.observation import IMAGE_KEYS, IMAGE_SHAPES, PROMPT
    from openpi.policies import policy_config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.training import checkpoints, config

    spec = profile("19999")
    metadata, stats = spec.contract(args.checkpoint)
    metadata["source_hz"] = spec.source_hz
    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("GPU inference required")
    checkpoint = Path(metadata["checkpoint"])
    norm = checkpoints.load_norm_stats(
        checkpoint / "assets", str(stats.parent.relative_to(checkpoint / "assets"))
    )
    policy = policy_config.create_trained_policy(
        config.get_config(metadata["config"]), checkpoint, norm_stats=norm
    )
    warmup = {"observation/state": np.zeros(54, dtype=np.float32), "prompt": PROMPT}
    warmup.update(
        {
            key: np.zeros(IMAGE_SHAPES[name], dtype=np.uint8)
            for name, key in IMAGE_KEYS.items()
        }
    )
    result = policy.infer(warmup)
    if np.asarray(result["actions"]).shape != (50, 54):
        raise RuntimeError("checkpoint did not produce (50, 54) actions")
    metadata["warmed_up"] = True
    args.contract.parent.mkdir(parents=True, exist_ok=True)
    args.contract.write_text(json.dumps(metadata, indent=2) + "\n")
    print("PI05 READY", flush=True)
    WebsocketPolicyServer(
        policy, host="127.0.0.1", port=args.port, metadata=metadata
    ).serve_forever()


if __name__ == "__main__":
    main()

"""Local deployment of the upstream model server with checkpoint trace identity."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

OPENPI_COMMIT = "215abfb217dbac7d5f1273282331b9b1866c0479"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", default="pi05_libero")
    parser.add_argument("--port", default=8017, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((args.checkpoint / "source-receipt.json").read_text())
    for file in receipt["files"]:
        sha = hashlib.sha256()
        with (args.checkpoint / file["path"]).open("rb") as stream:
            while data := stream.read(8 * 1024 * 1024):
                sha.update(data)
        if sha.hexdigest() != file["sha256"]:
            raise ValueError("checkpoint checksum differs: " + file["path"])
    import jax
    from openpi.policies import policy_config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.training import config

    source_root = Path(config.__file__).resolve().parents[3]
    source_commit = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if source_commit != OPENPI_COMMIT:
        raise ValueError("OpenPI source differs from the pinned client/config revision")
    tracked_diff = subprocess.check_output(
        [
            "git",
            "-C",
            str(source_root),
            "status",
            "--porcelain",
            "--untracked-files=no",
        ],
        text=True,
    )
    if tracked_diff:
        raise ValueError("OpenPI has modified tracked source files")
    devices = jax.devices()
    if not any(device.platform == "gpu" for device in devices):
        raise RuntimeError("actual GPU inference is required")
    trained = policy_config.create_trained_policy(
        config.get_config(args.config), args.checkpoint
    )
    identity = {
        "config": args.config,
        "checkpoint": receipt,
        "checkpoint_receipt_sha256": hashlib.sha256(
            (args.checkpoint / "source-receipt.json").read_bytes()
        ).hexdigest(),
        "rng_seed": 0,
        "devices": [str(d) for d in devices],
        "source": {
            "repo": "https://github.com/Physical-Intelligence/openpi",
            "commit": source_commit,
            "uv_lock_sha256": hashlib.sha256(
                (source_root / "uv.lock").read_bytes()
            ).hexdigest(),
        },
        "software": {
            p: version(p)
            for p in ("openpi", "jax", "jaxlib", "flax", "orbax-checkpoint")
        },
        "binding": f"127.0.0.1:{args.port}",
    }

    class TracePolicy:
        count = 0

        def infer(self, observation):
            self.count += 1
            result = trained.infer(observation)
            return {
                **result,
                "lia_trace": {
                    "server_call_index": self.count,
                    "rng_seed": 0,
                    "checkpoint_receipt_sha256": identity["checkpoint_receipt_sha256"],
                },
            }

    (args.output / "server.json").write_text(json.dumps(identity, indent=2) + "\n")
    print("MODEL_LOADED", args.config, identity["devices"], flush=True)
    WebsocketPolicyServer(
        policy=TracePolicy(),
        host="127.0.0.1",
        port=args.port,
        metadata={**trained.metadata, "lia_model_identity": identity},
    ).serve_forever()


if __name__ == "__main__":
    main()

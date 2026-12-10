#!/usr/bin/env python3
"""Serve Haomin's arm-only, absolute-target Lemon checkpoints."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.policies import lemon_arm12_policy, policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config as training_config
from serve_lemon_policy import PROMPT, checkpoint_sha256, file_sha256

ASSET_ID = "ur_o30/lemon_wrist_nextstate_no_stationary"


def make_config():
    return training_config.TrainConfig(
        name="pi05_lemon_arm12_nextstate_filtered_deploy",
        model=Pi0Config(pi05=True, action_dim=32, action_horizon=50,
                        max_token_len=256, discrete_state_input=True),
        data=training_config.SimpleDataConfig(
            repo_id=ASSET_ID,
            data_transforms=lambda _: transforms.Group(
                inputs=[lemon_arm12_policy.LemonArmInputs()],
                outputs=[lemon_arm12_policy.LemonArmOutputs()],
            ),
        ),
        # state_dim is the robot interface; extract 12 joints before normalization.
        policy_metadata={
            "model_family": "pi05", "state_dim": 52, "model_state_dim": 12,
            "action_dim": 12, "model_action_dim": 32, "action_horizon": 50,
            "action_hz": 10, "action_semantics": "absolute_joint_target_rad",
            "image_keys": ["cam0", "cam1", "cam2"], "image_color_order": "RGB",
            "image_sizes": {"cam0": [800, 1280, 3], "cam1": [480, 640, 3],
                            "cam2": [480, 640, 3]},
            "mask_right_wrist": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--smoke-test", action="store_true",
                        help="Synthetic inference only; never connect to the robot")
    args = parser.parse_args()
    root = args.checkpoint.expanduser().resolve()
    norm = root / "assets" / ASSET_ID / "norm_stats.json"
    if not (root / "params").is_dir() or not norm.is_file():
        parser.error("checkpoint must contain params and matching arm12 normalization")
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    stats = json.loads(norm.read_text())["norm_stats"]
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            values = np.asarray(stats[key][field])
            if values.shape != (12,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid arm12 normalization: {key}/{field}")
    config = make_config()
    policy = policy_config.create_trained_policy(config, root, default_prompt=PROMPT)
    policy.metadata.update({
        "checkpoint_sha256": checkpoint_sha256(root),
        "norm_stats_sha256": file_sha256(norm),
        "openpi_git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
        ).strip(),
        "input_adapter": "lemon_arm12_policy.LemonArmInputs",
    })
    print(json.dumps(policy.metadata, ensure_ascii=False), flush=True)
    if args.smoke_test:
        state = np.zeros(52, dtype=np.float32)
        state[:6] = stats["state"]["mean"][:6]
        state[26:32] = stats["state"]["mean"][6:]
        observation = {"observation/state": state, "prompt": PROMPT}
        for key in ("image", "left_wrist_image", "right_wrist_image"):
            observation[f"observation/{key}"] = np.zeros((224, 224, 3), dtype=np.uint8)
        actions = np.asarray(policy.infer(observation)["actions"])
        if actions.shape != (50, 12) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid inference output: {actions.shape}")
        print("SMOKE TEST PASSED: finite actions (50, 12); no robot connected", flush=True)
        return
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port,
                          metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()

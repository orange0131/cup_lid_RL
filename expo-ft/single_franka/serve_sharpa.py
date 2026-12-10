"""Serve a checkpoint-bound Sharpa VLA without creating a robot or EXPO learner."""

import argparse
import json
import logging
from pathlib import Path
import time

import numpy as np

from single_franka.sharpa_model import build_config, read_contract


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--rtc-prefix", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    contract = read_contract(args.checkpoint)
    metadata = dict(
        profile="left_fr3_sharpa_position_v2",
        checkpoint=str(contract.checkpoint),
        config=contract.config_name,
        asset_id=contract.asset_id,
        checkpoint_identity_sha256=contract.identity_sha256,
        normalization_sha256=contract.norm_sha256,
        physical_action_dim=29,
        model_action_dim=32,
        raw_state_dim=58,
        action_horizon=50,
        action_hz=30,
        rtc_max_delay=10,
        inference_prefix_length=0,
        state_indices=list(contract.state_indices),
        joint_names=list(contract.joint_names),
        joint_unit="rad",
        wire_action_semantics="absolute",
        arm_delta_dimensions=list(range(7)),
        default_prompt=contract.prompt,
        input_keys=[
            "observation/state",
            "observation/image",
            "observation/wrist_image",
        ],
    )
    if args.rtc_prefix:
        metadata.update(
            inference_prefix_length="dynamic",
            rtc_prefix_protocol=1,
            rtc_prefix_max_steps=10,
        )
    report = dict(
        status="contract_passed",
        robot_connected=False,
        training_enabled=False,
        contract=metadata,
        synthetic_shape_test=not args.check_only,
    )

    def save():
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n"
            )

    if args.check_only:
        save()
        return
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    config = build_config(contract)
    started = time.monotonic()
    policy = create_trained_policy(
        config, contract.checkpoint, default_prompt=contract.prompt
    )
    report["load_s"] = time.monotonic() - started
    norm_file = contract.checkpoint / "assets" / contract.asset_id / "norm_stats.json"
    means = json.loads(norm_file.read_text())["norm_stats"]["state"]["mean"]
    state = np.zeros(58, dtype=np.float32)
    state[list(contract.state_indices)] = means
    observation = {
        "observation/state": state,
        "prompt": contract.prompt,
        "observation/image": np.full((224, 224, 3), 127, np.uint8),
        "observation/wrist_image": np.full((224, 224, 3), 127, np.uint8),
    }
    elapsed = []
    for _ in range(4):
        started = time.monotonic()
        result = policy.infer(observation)
        assert (
            result["actions"].shape == (50, 29) and np.isfinite(result["actions"]).all()
        )
        elapsed.append(time.monotonic() - started)
    if args.rtc_prefix:
        from single_franka.sharpa_prefix import (
            SharpaPrefixPolicy,
            SharpaPrefixServerPolicy,
        )

        prefix_policy = SharpaPrefixPolicy(policy)
        reference = result["actions"]
        timings = []
        for length in range(1, 11):
            prefix_policy.infer(
                observation, prefix_actions=reference, prefix_length=length
            )
            started = time.monotonic()
            prefix_policy.infer(
                observation, prefix_actions=reference, prefix_length=length
            )
            timings.append(time.monotonic() - started)
        metadata["rtc_inference_budget_s"] = max(
            0.1, float(np.percentile(timings, 95)) + 1 / 30
        )
        if metadata["rtc_inference_budget_s"] + 0.05 >= 10 / 30:
            raise RuntimeError(
                "warmed inference cannot fit the checkpoint's 10-step prefix horizon"
            )
        report.update(
            rtc_prefix_warmed_lengths=list(range(1, 11)), rtc_prefix_warmed_s=timings
        )
        policy = SharpaPrefixServerPolicy(prefix_policy)
    report.update(
        status="passed",
        output_shape=[50, 29],
        first_inference_s=elapsed[0],
        warmed_inference_s=elapsed[1:],
    )
    save()
    if not args.smoke_only:
        logging.info(
            "SHARPA_MODEL_READY: ws://%s:%d ; no robot connected", args.host, args.port
        )
        WebsocketPolicyServer(
            policy, host=args.host, port=args.port, metadata={"contract": metadata}
        ).serve_forever()


if __name__ == "__main__":
    main()

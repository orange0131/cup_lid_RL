"""Single-GPU base VLA with the same RTC RPC used by the remote EXPO service."""

import argparse
import dataclasses
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import time

import jax
import numpy as np


class LocalPolicy:
    def __init__(self, policy, timing_path, *, rtc_guidance_enabled=False):
        self.policy = policy
        self.timing_path = Path(timing_path)
        self.phase = "warmup"
        self.call = 0
        self.rtc_guidance_enabled = rtc_guidance_enabled
        self.rtc_inference_budget_s = 0.3
        self.last_rtc_info = None

    def __call__(self, observation, *, rtc_context=None):
        started = time.monotonic()
        if (
            self.rtc_guidance_enabled
            and self.phase == "rollout"
            and rtc_context is None
        ):
            raise RuntimeError("original RTC requires execution reference context")
        kwargs = dict(rtc_context=rtc_context) if self.rtc_guidance_enabled else {}
        result = self.policy.infer(dict(observation), **kwargs)
        self.last_rtc_info = getattr(self.policy, "last_info", None)
        actions = np.asarray(jax.device_get(result["actions"]), dtype=np.float32)
        if actions.shape != (50, 7) or not np.isfinite(actions).all():
            raise ValueError("local VLA must return finite 50x7 absolute joint targets")
        seconds = time.monotonic() - started
        self.call += 1
        row = dict(call=self.call, phase=self.phase, inference_total_s=seconds)
        if self.last_rtc_info is not None:
            row.update(
                {
                    key: self.last_rtc_info[key]
                    for key in ("algorithm", "guided", "delay_steps", "overlap_steps")
                }
            )
        with self.timing_path.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        logging.info(
            "Local VLA: phase=%s call=%d total=%.3fs", self.phase, self.call, seconds
        )
        return actions


def build_config(checkpoint, *, rtc=False):
    from single_franka.checkpoint_runtime.pi0_config import Pi0Config
    from single_franka.model import get_config
    from single_franka.rtc_model import identity

    values = identity(checkpoint)
    config = get_config(
        assets_dir=str(checkpoint / "assets"),
        asset_id=values["asset_id"],
        rtc_checkpoint=True,
        lora_finetune=False,
    )
    # Use the checkpoint's zero-prefix single-candidate sampler.
    if rtc:
        from single_franka.guided_rtc import GuidedConfig

        return dataclasses.replace(
            config, model=GuidedConfig(**dataclasses.asdict(config.model))
        )
    return dataclasses.replace(
        config, model=Pi0Config(**dataclasses.asdict(config.model))
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8102)
    parser.add_argument("--rollout_episodes", type=int, default=1)
    parser.add_argument("--rollout_dry_run", action="store_true")
    parser.add_argument("--benchmark_requests", type=int, default=10)
    parser.add_argument("--rtc", choices=("original", "disabled"), default="original")
    parser.add_argument("--rtc_guidance_beta", type=float, default=5.0)
    parser.add_argument("--validate_rtc", action="store_true")
    parser.add_argument(
        "--output_dir", type=Path, default=Path(".deploy/local-vla/runs")
    )
    parser.add_argument("--run_name", default=None)
    args = parser.parse_args(argv)
    if args.rollout_episodes < 1 or args.benchmark_requests < 1:
        parser.error("positive rollout_episodes and benchmark_requests required")
    if args.validate_rtc and (args.rtc != "original" or not args.rollout_dry_run):
        parser.error("--validate_rtc requires --rtc original --rollout_dry_run")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    checkpoint = args.checkpoint.resolve()
    os.environ["EXPO_SFT_CHECKPOINT"] = str(checkpoint)
    from configs.task.single_franka_rtc import get_config as task_config
    from openpi.policies.policy_config import create_trained_policy
    from single_franka.data import load
    from single_franka.vla_rollout import run

    task = task_config()
    if task.synthetic_validation:
        raise ValueError(
            "local inference requires a real recorded initialization observation"
        )
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise ValueError(
            "local VLA requires exactly one visible GPU; use EXPO_LOCAL_GPU"
        )
    name = args.run_name or "local_vla_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output_dir / name
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "local_inference.json"
    report = dict(
        status="loading",
        checkpoint=str(checkpoint),
        device=str(devices[0]),
        device_kind=devices[0].device_kind,
        parameter_dtype="bfloat16",
        model_runtime="checkpoint_runtime",
        action_shape=[50, 7],
        control_hz=20,
        execution_steps=8,
        prefix_length=0,
        rtc=args.rtc,
        rtc_guidance_beta=args.rtc_guidance_beta,
        training_updates=0,
        optimizer_created=False,
        target_model_created=False,
        checkpoint_identity_sha256=task.control_contract.checkpoint_identity_sha256,
        normalization_sha256=task.control_contract.normalization_sha256,
        source_identity_sha256=hashlib.sha256(
            (checkpoint / "deployment_identity.json").read_bytes()
        ).hexdigest(),
    )

    def save():
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    try:
        rtc = args.rtc == "original"
        config = build_config(checkpoint, rtc=rtc)
        observation = load(args.dataset, task)[0]["observations"]
        started = time.monotonic()
        model_policy = create_trained_policy(
            config, checkpoint, default_prompt=task.language_instruction
        )
        if rtc:
            from single_franka.guided_rtc import GuidedPolicy

            model_policy = GuidedPolicy(model_policy, beta=args.rtc_guidance_beta)
        policy = LocalPolicy(
            model_policy, output / "inference_timing.jsonl", rtc_guidance_enabled=rtc
        )
        report["model_load_s"] = time.monotonic() - started
        reference = policy(observation)
        context = None
        if rtc:
            context = dict(
                protocol=1,
                has_previous=True,
                reference_actions=reference,
                delay_steps=8,
                overlap_steps=42,
                source_inference_id="offline_warmup",
            )
            policy(observation, rtc_context=context)
        policy.phase = "benchmark"
        samples = []
        for _ in range(args.benchmark_requests):
            started = time.monotonic()
            policy(observation, rtc_context=context)
            samples.append(time.monotonic() - started)
        report["warmed_inference"] = dict(
            requests=len(samples),
            median_s=float(np.median(samples)),
            p95_s=float(np.percentile(samples, 95)),
            min_s=float(np.min(samples)),
            max_s=float(np.max(samples)),
        )
        report["status"] = "offline_passed"
        policy.rtc_inference_budget_s = report["warmed_inference"]["p95_s"] + 0.05
        if args.validate_rtc:
            from single_franka.guided_rtc import validate_guidance

            report["rtc_validation"], arrays = validate_guidance(
                model_policy, observation
            )
            np.savez_compressed(output / "rtc_comparison.npz", **arrays)
        save()
        logging.info("LOCAL_VLA_OFFLINE_PASSED: %s", report)
        policy.phase = "rollout"
        result = run(
            policy,
            task,
            host=args.host,
            port=args.port,
            episodes=args.rollout_episodes,
            dry_run=args.rollout_dry_run,
            output=output / "vla_rollout.json",
        )
        report["status"] = result["status"]
        save()
    except BaseException as error:
        report.update(
            status="failed", error_type=type(error).__name__, error=str(error)
        )
        save()
        raise


if __name__ == "__main__":
    main()

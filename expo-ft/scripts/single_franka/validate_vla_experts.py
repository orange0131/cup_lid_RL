"""CPU-only validation of expert sources and VLA labels; no robot or learner."""

import argparse
import json
import logging
import os
from pathlib import Path
import time

os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np

from single_franka.expert_data import SuccessExpertPool, select_latest
from single_franka.model import get_config
from single_franka.rtc_model import identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--checkpoint", default=os.environ.get("EXPO_SFT_CHECKPOINT"), required=False
    )
    parser.add_argument(
        "--output", default=".deploy/validation-vla-experts/report.json"
    )
    args = parser.parse_args()
    if not args.checkpoint:
        parser.error("--checkpoint or EXPO_SFT_CHECKPOINT is required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = Path(args.checkpoint)
    values = identity(root)
    config = get_config(
        assets_dir=str(root / "assets"),
        asset_id=values["asset_id"],
        rtc_checkpoint=True,
    )
    manifest = select_latest(args.dataset)
    start = time.monotonic()
    pool = SuccessExpertPool(manifest, config)
    load_seconds = time.monotonic() - start

    # Check the first and last full window of every selected episode.
    from openpi import transforms

    data = config.data.create(config.assets_dirs, config.model)
    inverse = transforms.Unnormalize(
        data.norm_stats, use_quantiles=data.use_quantile_norm
    )
    base = 0
    maximum_error = 0.0
    for ep in pool.episodes:
        count = len(ep["states"]) - pool.horizon + 1
        for offset in (0, count - 1):
            sample = pool._sample_window(base + offset)
            restored = inverse(
                {"actions": sample["actions"][..., :7], "state": sample["state"][:7]}
            )
            error = np.max(
                np.abs(
                    restored["actions"]
                    + restored["state"]
                    - ep["actions"][offset : offset + 50]
                )
            )
            maximum_error = max(maximum_error, float(error))
        base += count
    if maximum_error > 5e-6:
        raise ValueError(
            f"expert delta normalization round trip failed: {maximum_error}"
        )
    timings = []
    for _ in range(5):
        start = time.monotonic()
        batch = pool.sample(16)
        timings.append(time.monotonic() - start)
    assert batch["actions"].shape == (16, 50, 32)
    assert batch["state"].dtype == np.float32
    assert batch["actions"].dtype == np.float32
    assert not {"rewards", "dones", "masks", "next_state", "is_hil"}.intersection(batch)
    report = dict(
        status="passed",
        cpu_only=True,
        robot_connected=False,
        learner_updated=False,
        dataset_root=manifest["dataset_root"],
        episode_indices=[ep["episode_index"] for ep in manifest["episodes"]],
        total_frames=manifest["total_frames"],
        eligible_windows=pool.size,
        image_gib=pool.image_bytes / 2**30,
        load_seconds=load_seconds,
        expert_batch16_seconds=float(np.median(timings)),
        delta_roundtrip_max_abs_error_rad=maximum_error,
        action_shape=list(batch["actions"].shape),
        vla_batch=dict(expert=16, online_success=48),
        critic_experts=0,
        edit_actor_experts=0,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    output.with_name("expert_selection.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

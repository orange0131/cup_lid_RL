"""Check RTC parameter names/shapes without loading weight arrays or using a GPU."""

import argparse
import json
from pathlib import Path

import flax.nnx as nnx
from flax.traverse_util import flatten_dict
import jax
import orbax.checkpoint as ocp

from single_franka.model import get_config
from single_franka.rtc_model import identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=".deploy/checkpoints/pi05_single_RTC")
    parser.add_argument("--output", default=".deploy/rtc5999/parameter_shapes.json")
    args = parser.parse_args()
    root = Path(args.checkpoint).resolve()
    values = identity(root)
    config = get_config(
        assets_dir=str(root / "assets"),
        asset_id=values["asset_id"],
        rtc_checkpoint=True,
    )
    expected = flatten_dict(
        jax.eval_shape(
            lambda: nnx.state(config.model.create(jax.random.key(0))).to_pure_dict()
        )
    )
    metadata = ocp.PyTreeCheckpointer().metadata(root / "params")["params"]
    saved = {
        key[:-1] if key[-1] == "value" else key: item
        for key, item in flatten_dict(metadata).items()
    }
    if expected.keys() != saved.keys():
        raise ValueError("checkpoint parameter names differ from runtime model")
    mismatches = [
        "/".join(key)
        for key in expected
        if tuple(expected[key].shape) != tuple(saved[key].shape)
    ]
    if mismatches:
        raise ValueError(f"checkpoint parameter shape mismatches: {mismatches}")

    def trace_runtime(observation, actions):
        model = config.model.create(jax.random.key(0))
        sampled = model.sample_actions(jax.random.key(1), observation, num_samples=2, train=False)
        loss = model.compute_loss(jax.random.key(2), observation, actions, train=True)
        return sampled, loss

    sampled, loss = jax.eval_shape(trace_runtime, *config.model.inputs_spec(batch_size=1))
    if sampled.shape != (2, 50, 32) or loss.shape != (1, 50):
        raise ValueError("RTC inference/training trace shape mismatch")
    report = dict(
        status="passed",
        parameters=len(expected),
        checkpoint=str(root),
        model="pinned RTC + EXPO zero-prefix multi-candidate sampling",
        full_weights_loaded=False,
        gpu_used=False,
        inference_trace_shape=list(sampled.shape),
        rtc_training_loss_trace_shape=list(loss.shape),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

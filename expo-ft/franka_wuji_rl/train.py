"""Run from the repository root: python -m franka_wuji_rl.train --help."""
import argparse
import ast
from dataclasses import asdict
import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np

from .client import ClientConfig, RobotClient
from .recording import load_episode
from .replay import Replay
from .rewards import HumanReward, LLMReward
from .training import TrainingConfig, train


def import_callable(reference):
    module, separator, attribute = reference.partition(":")
    if not separator or not module or not attribute:
        raise ValueError("callback must be module:function")
    result = getattr(importlib.import_module(module), attribute)
    if not callable(result):
        raise TypeError(f"{reference} is not callable")
    return result


def checkpoint_metadata(path):
    import tensorstore as ts

    path = Path(path).resolve()
    metadata_file = path / "params" / "_METADATA"
    metadata = json.loads(metadata_file.read_text())
    tree = metadata["tree_metadata"]
    # Orbax write_shape describes a write shard, not the global parameter.
    # Read only Zarr metadata; do not materialize any model weights.
    storage = {"driver": "file", "path": str(path / "params") + "/"}
    if (path / "params" / "manifest.ocdbt").exists():
        storage = {"driver": "ocdbt", "base": storage}
    kv = ts.KvStore.open(storage).result()
    projections = {}
    for key in tree:
        parts = ast.literal_eval(key)
        if len(parts) < 3 or parts[1] not in {"action_in_proj", "action_out_proj"}:
            continue
        array_key = ".".join(parts) + "/.zarray"
        result = kv.read(array_key).result()
        if not result.value:
            raise ValueError(f"missing global Zarr metadata: {array_key}")
        projections[f"{parts[1]}.{parts[2]}"] = json.loads(result.value)["shape"]
    expected = {"action_in_proj.kernel": [54, 1024], "action_in_proj.bias": [1024],
                "action_out_proj.kernel": [1024, 54], "action_out_proj.bias": [54]}
    if projections != expected:
        raise ValueError(f"checkpoint is not the expected 54D Pi05: {projections=}")
    return {"checkpoint": str(path), "action_dim": 54,
            "projection_shapes": projections,
            "lora_leaves": sum("lora" in k for k in tree),
            "params_metadata_sha256": hashlib.sha256(metadata_file.read_bytes()).hexdigest()}


def validate_norm(path):
    content = Path(path).read_bytes()
    stats = json.loads(content)["norm_stats"]
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            value = np.asarray(stats[key][field], dtype=float)
            if value.shape != (54,) or not np.isfinite(value).all():
                raise ValueError(f"norm {key}.{field} must contain 54 finite numbers")
        if (np.asarray(stats[key]["q99"]) < stats[key]["q01"]).any():
            raise ValueError(f"invalid quantile range for {key}")
    return hashlib.sha256(content).hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="/home/user/Downloads/29999", help="SFT directory containing params/")
    p.add_argument("--norm-stats", help="exact SFT norm_stats.json; never inferred from sibling tasks")
    p.add_argument("--instruction")
    p.add_argument("--control-hz", type=float)
    p.add_argument("--endpoint", help="local robotd WebSocket URL reachable from GPU server")
    p.add_argument("--robot-id", default="franka_wuji")
    p.add_argument("--state-key", default="joint_pos")
    p.add_argument("--cameras", nargs=3, default=("cam0", "cam1", "cam2"))
    p.add_argument("--timeout-s", type=float, default=30.)
    p.add_argument("--reward", choices=("human", "llm"), default="human")
    p.add_argument("--llm-judge", help="module:function accepting RewardContext and returning Verdict")
    p.add_argument("--prepare-episode", help="module:function(episode_index), called while stopped; default manual reset")
    p.add_argument("--config-factory", help="module:function returning the original openpi TrainConfig")
    p.add_argument("--output", default="franka_wuji_rl/runs/online")
    p.add_argument("--demo-dir", help="optional directory of this client's episode NPZ files")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--replan-steps", type=int, default=8)
    p.add_argument("--episode-steps", type=int, default=200)
    p.add_argument("--total-steps", type=int, default=10000)
    p.add_argument("--capacity", type=int, default=1000, help="replay transitions, retaining three raw RGB frames per observation")
    p.add_argument("--discount", type=float, default=.99)
    p.add_argument("--edit-scale", type=float, default=.2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--utd-ratio", type=int, default=1)
    p.add_argument("--warmup-windows", type=int, default=32)
    p.add_argument("--updates-per-step", type=int, default=1)
    p.add_argument("--checkpoint-interval", type=int, default=100, help="learner updates")
    p.add_argument("--fsdp-devices", type=int, default=1)
    p.add_argument("--actor-all-episodes", action="store_true", help="default: actor BC uses only successful episodes")
    p.add_argument("--inspect-checkpoint", action="store_true", help="CPU metadata only; list norm candidates; no robot connection")
    p.add_argument("--preflight", action="store_true", help="CPU argument/checkpoint/norm checks; no GPU or robot connection")
    p.add_argument("--check-model", action="store_true", help="GPU synthetic inference + one update; no robot or checkpoint writes")
    return p


def manual_prepare(index):
    input(f"回合 {index}: 机器人已停止。复位场景和姿态后按 Enter 开始；Ctrl-C 退出。 ")


def main(argv=None):
    args = parser().parse_args(argv)
    manifest = checkpoint_metadata(args.checkpoint)
    if args.inspect_checkpoint:
        manifest["norm_candidates"] = [str(p) for p in Path(args.checkpoint).rglob("norm_stats.json")]
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    if not args.norm_stats or not args.instruction or args.control_hz is None:
        raise ValueError("--norm-stats, --instruction and --control-hz must match SFT and are required")
    manifest["norm_sha256"] = validate_norm(args.norm_stats)
    client_config = ClientConfig(args.instruction, args.control_hz, tuple(args.cameras),
                                 state_key=args.state_key, max_episode_steps=args.episode_steps)
    training_config = TrainingConfig(args.total_steps, args.batch_size, args.utd_ratio, args.warmup_windows,
                                     args.updates_per_step, args.checkpoint_interval, not args.actor_all_episodes)
    replay = Replay(args.capacity, args.replan_steps, args.horizon, args.discount, args.seed)
    if (args.capacity < args.episode_steps or args.warmup_windows > args.capacity
            or args.episode_steps < args.replan_steps or args.fsdp_devices < 1 or args.batch_size < 2
            or not np.isfinite(args.edit_scale) or args.edit_scale <= 0):
        raise ValueError("invalid replay/episode/warmup/FSDP/edit settings")
    if args.reward == "llm" and not args.llm_judge:
        raise ValueError("--reward llm requires --llm-judge module:function")
    manifest.update(arguments=vars(args), client=asdict(client_config), training=asdict(training_config))
    if args.preflight:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    if not args.check_model and not args.endpoint:
        raise ValueError("--endpoint is required for rollout")
    if not args.check_model and Path(args.output).exists():
        raise FileExistsError(f"choose a new --output directory: {args.output}")
    # Set before importing JAX. Prevent each GPU allocator from grabbing 75%.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from .runtime import ExpoBackend, synthetic_observation
    backend = ExpoBackend(args, config_factory=import_callable(args.config_factory) if args.config_factory else None)
    if args.check_model:
        from .replay import Window
        try:
            obs = synthetic_observation(args.instruction)
            actions, _ = backend.sample(obs, backend.initial_snapshot, only_base=True)
            window = Window(obs, actions, obs, 0., 1., False)
            snapshot, metrics = backend.update([window] * (args.batch_size * args.utd_ratio),
                                               [window] * args.batch_size if not args.actor_all_episodes else None)
            backend.sample(obs, snapshot, only_base=False)
            print(json.dumps({"check_model": "passed", "synthetic_update": metrics}, indent=2))
        finally:
            backend.close()
        return
    output = Path(args.output)
    client = None
    try:
        output.mkdir(parents=True, exist_ok=False)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        if args.demo_dir:
            for path in sorted(Path(args.demo_dir).glob("*.npz")):
                replay.add(load_episode(path))
        reward = LLMReward(import_callable(args.llm_judge)) if args.reward == "llm" else HumanReward()
        prepare = import_callable(args.prepare_episode) if args.prepare_episode else manual_prepare
        # Compile sampling before acquiring control; the full learner compiles on
        # its own GPU when the first completed rollout batch is available.
        backend.sample(synthetic_observation(args.instruction), backend.initial_snapshot, only_base=True)
        client = RobotClient.connect(args.endpoint, args.robot_id, client_config, reward,
                                      timeout_s=args.timeout_s, token=os.environ.get("LIA_ROBOT_TOKEN"))
        print("奖励：1 成功 / 2 失败 / q 中止回合，输入后按 Enter；无输入则继续。")
        train(client, backend, replay, training_config, output, prepare_episode=prepare)
    finally:
        if client is not None:
            client.close()
        backend.close()


if __name__ == "__main__":
    main()

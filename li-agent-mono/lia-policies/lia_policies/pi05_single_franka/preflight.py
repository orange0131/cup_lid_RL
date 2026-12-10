"""Read-only checkpoint and LeRobot v2.1 checks, without loading a model."""

import json
from pathlib import Path

import numpy as np

from .protocol import JOINT_NAMES


def check_assets(config, dataset_root):
    checkpoint, root = Path(config.checkpoint_ref), Path(dataset_root)
    if not (checkpoint / "params").is_dir() or not any(
        (checkpoint / "params").iterdir()
    ):
        raise ValueError("checkpoint must contain a nonempty params directory")
    norms = json.loads(
        (checkpoint / "assets" / config.asset_id / "norm_stats.json").read_text()
    )["norm_stats"]
    for key in ("state", "actions"):
        for stat in ("mean", "std", "q01", "q99"):
            value = np.asarray(norms[key][stat])
            if value.shape != (7,) or not np.isfinite(value).all():
                raise ValueError(f"invalid seven-joint normalization: {key}.{stat}")
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v2.1" or info.get("fps") != 20:
        raise ValueError("LeRobot v2.1 at 20 Hz required")
    for key in ("observation.state", "action"):
        feature = info["features"][key]
        if feature["shape"] != [7] or feature.get("names") != [
            n + ".position" for n in JOINT_NAMES
        ]:
            raise ValueError(f"wrong trained joint ordering: {key}")
    for key in ("observation.images.cam_head", "observation.images.wrist_left"):
        feature = info["features"][key]
        if (
            feature["dtype"] != "video"
            or len(feature["shape"]) != 3
            or feature["shape"][-1] != 3
        ):
            raise ValueError(f"RGB video feature required: {key}")
    tasks = [
        json.loads(line)
        for line in (root / "meta/tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not tasks or any(task.get("task") != config.prompt for task in tasks):
        raise ValueError("deployment prompt does not match dataset tasks.jsonl")
    for name in ("episodes.jsonl", "episodes_stats.jsonl"):
        if not (root / "meta" / name).is_file():
            raise ValueError(f"missing v2.1 metadata: {name}")
    return {
        "checkpoint": str(checkpoint),
        "dataset": str(root),
        "episodes": info["total_episodes"],
        "fps": info["fps"],
        "physical_action_dim": 7,
        "horizon": config.horizon,
    }

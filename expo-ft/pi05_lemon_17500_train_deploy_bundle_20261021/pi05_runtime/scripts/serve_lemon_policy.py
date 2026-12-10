#!/usr/bin/env python3
"""Serve a trained Lemon Pi0.5 checkpoint with a verifiable deployment contract."""

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config as training_config

PROMPT = "Scoop the lemon slice into the cup while the left hand supports it."
CACHE_NAME = ".lemon_checkpoint_sha256.json"
DEFAULT_DATASET = Path("/home/descfly/Convert_data/outputs/ur_o30/lemon_move_pi05_auto")
RGBD_DATASET = DEFAULT_DATASET.with_name("lemon_move_pi05_rgbd")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_sha256(root: Path) -> str:
    files = sorted(path for path in root.rglob("*") if path.is_file() and path.name != CACHE_NAME)
    signature = [[str(path.relative_to(root)), path.stat().st_size, path.stat().st_mtime_ns] for path in files]
    cache = root / CACHE_NAME
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved.get("signature") == signature:
            return saved["sha256"]
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(bytes.fromhex(file_sha256(path)))
    value = digest.hexdigest()
    cache.write_text(json.dumps({"signature": signature, "sha256": value}) + "\n")
    return value


def config_for_dataset(config_name: str, dataset: Path, asset_id: str, *, mask_right_wrist: bool = False):
    manifest = json.loads((dataset / "conversion/manifest.json").read_text())
    repo_id = manifest["config"]["repo_id"]
    if repo_id != asset_id:
        raise ValueError(f"checkpoint asset {asset_id!r} != dataset repo_id {repo_id!r}")
    config = training_config.get_config(config_name)
    config = dataclasses.replace(config, data=dataclasses.replace(
        config.data, mask_right_wrist=mask_right_wrist))
    if config.data.with_depth:
        depth = json.loads((dataset / "meta/depth.json").read_text())
        expected = {"units": "metres", "range_inclusive_m": [0.1, 1.0],
                    "invalid_value": -1, "uint16_scale_m": 0.001,
                    "image_key": "observation.images.cam0_depth",
                    "encoding": "0=invalid; valid=1+round(254*(metres-min)/(max-min)); repeated RGB channels"}
        if any(depth.get(key) != value for key, value in expected.items()):
            raise ValueError("RGB-D dataset depth encoding does not match the model contract")
        # Serving uses checkpoint normalization and live camera masks, not training splits/weights.
        return dataclasses.replace(config, data=dataclasses.replace(
            config.data, repo_id=repo_id, inference_only=True, annotations_path=None))
    split_path = dataset / "conversion/splits.json"
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    data = dataclasses.replace(config.data, repo_id=repo_id, split_path=str(split_path))
    if data.annotations_path is not None:
        annotation_path = Path(data.annotations_path)
        if not annotation_path.is_absolute():
            annotation_path = split_path.parent / annotation_path
        rules = json.loads(annotation_path.read_text())["training_rules"]
        # Training-only episode selection must not tie serving to an old dataset snapshot.
        if rules["mask_right_wrist"] is False and rules["camera_masks"] == []:
            data = dataclasses.replace(data, annotations_path=None)
    return dataclasses.replace(config, data=data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", default="pi05_lemon_lora")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--mask-right-wrist", action="store_true", help="置零右手图像并屏蔽其视觉 attention tokens")
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_dir() or not 1 <= args.port <= 65535:
        parser.error("checkpoint must be a directory and port must be in 1..65535")
    norm_files = list((checkpoint / "assets").rglob("norm_stats.json"))
    if len(norm_files) != 1:
        parser.error(f"expected exactly one norm_stats.json below checkpoint/assets, found {len(norm_files)}")
    default_dataset = RGBD_DATASET if training_config.get_config(args.config).data.with_depth else DEFAULT_DATASET
    dataset = (args.dataset or default_dataset).expanduser().resolve()
    asset_id = norm_files[0].parent.relative_to(checkpoint / "assets").as_posix()
    config = config_for_dataset(args.config, dataset, asset_id, mask_right_wrist=args.mask_right_wrist)

    policy = policy_config.create_trained_policy(
        config, checkpoint, default_prompt=PROMPT
    )
    features = json.loads((dataset / "meta/info.json").read_text())["features"]
    policy.metadata.update(
        {
            "checkpoint_sha256": checkpoint_sha256(checkpoint),
            "norm_stats_sha256": file_sha256(norm_files[0]),
            "mask_right_wrist": args.mask_right_wrist,
            "image_sizes": {
                name: features[f"observation.images.{name}"]["shape"]
                for name in config.policy_metadata["image_keys"]
            },
        }
    )
    print(json.dumps(policy.metadata, ensure_ascii=False), flush=True)
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()

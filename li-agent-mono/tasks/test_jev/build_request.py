"""Build or submit the real two-view, seven-joint cup-lid history request."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from lia_policies.pi05_single_franka.jev_reward import (
    DecisionsClient,
    History,
    load_key,
)
from lia_policies.pi05_single_franka.protocol import JOINT_NAMES, PROMPT


def build(dataset, settings, *, episode=0, at=20.0):
    root = Path(dataset)
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1" or info["fps"] != 20:
        raise ValueError("expected the 20 Hz LeRobot v2.1 cup-lid dataset")
    feature = info["features"]["observation.state"]
    if feature["shape"] != [7] or feature["names"] != [
        name + ".position" for name in JOINT_NAMES
    ]:
        raise ValueError("dataset joint order differs from single-left task")
    tasks = [
        json.loads(row)
        for row in (root / "meta/tasks.jsonl").read_text().splitlines()
        if row.strip()
    ]
    if any(row["task"] != PROMPT for row in tasks):
        raise ValueError("dataset task differs from cup-lid reward")
    chunk = episode // info.get("chunks_size", 1000)
    table = pq.read_table(
        root / info["data_path"].format(episode_index=episode, episode_chunk=chunk)
    )
    if at < 2 or round(at * 20) >= len(table):
        raise ValueError("requested time is outside the recorded episode")
    times = np.arange(0, at - 2 + 1e-8, 2).tolist() + [
        at - 1.5 + i / 10 for i in range(16)
    ]
    cameras = {}
    history = History()
    try:
        for camera, key in (
            ("cam0", "observation.images.cam_head"),
            ("cam1", "observation.images.wrist_left"),
        ):
            cameras[camera] = cv2.VideoCapture(
                str(
                    root
                    / info["video_path"].format(
                        episode_index=episode, episode_chunk=chunk, video_key=key
                    )
                )
            )
        for t in times:
            index = round(t * 20)
            actual = float(table["timestamp"][index].as_py())
            if abs(actual - t) > 0.0251:
                raise ValueError("dataset frame time differs from declared 20 Hz")
            images = {}
            for name, camera in cameras.items():
                camera.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = camera.read()
                if not ok:
                    raise ValueError(f"cannot decode {name} frame {index}")
                images[name] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            history.add(actual, table["observation.state"][index].as_py(), images)
    finally:
        for camera in cameras.values():
            camera.release()
    request = history.request(settings, at=at)
    request["state"]["provenance"] = {
        "source": "recorded demonstration",
        "episode_index": episode,
        "joint_source": "observation.state",
        "video_time_source": "dataset 20 Hz frame index",
        "action_column_omitted": "next-state SFT labels are not executed commands",
    }
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default="/home/litchi/ZH/remote-2/datasets-pi05/cap_lerobot_v2.1"
    )
    parser.add_argument("--settings", default="data/rewards/single_franka_cap.jev.json")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--at", type=float, default=20)
    parser.add_argument(
        "--output", default="tasks/test_jev/example_request_long_t20.json"
    )
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args()
    settings = json.loads(Path(args.settings).read_text())
    request = build(args.dataset, settings, episode=args.episode, at=args.at)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n")
    summary = {
        "request": str(output),
        "frames": len(request["state"]["frames"]),
        "images": len(request["assets"]),
        "joints": len(request["state"]["joint_names"]),
        "request_bytes": output.stat().st_size,
    }
    if args.send:
        decision, response = DecisionsClient(
            load_key(args.env_file), settings
        ).evaluate(request)
        output.with_suffix(".response.json").write_text(
            json.dumps(response, ensure_ascii=False, indent=2) + "\n"
        )
        output.with_suffix(".decision.json").write_text(
            json.dumps(decision, ensure_ascii=False, indent=2) + "\n"
        )
        summary["decision"] = decision
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

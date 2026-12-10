"""Recorded observations for initialization; unlabelled SFT data never seeds RL replay."""

import json
from pathlib import Path

import cv2
import numpy as np

from .schema import CAMERAS, JOINTS, observation


def load(root, task, num_data=0):
    import pyarrow.parquet as pq

    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v2.1" or info.get("fps") != 20:
        raise ValueError("20 Hz LeRobot v2.1 required")
    for key in ("observation.state", "action"):
        feature = info["features"][key]
        if feature["shape"] != [7] or tuple(feature["names"]) != tuple(
            n + ".position" for n in JOINTS
        ):
            raise ValueError("single-Franka dataset joint order mismatch")
    tasks = [
        json.loads(line)
        for line in (root / "meta/tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not tasks or any(row["task"] != task.language_instruction for row in tasks):
        raise ValueError("dataset instruction differs from the deployed task")
    table = pq.read_table(
        root / info["data_path"].format(episode_index=0, episode_chunk=0)
    )
    states = np.asarray(table["observation.state"].to_pylist(), np.float32)
    images = []
    for key in CAMERAS:
        path = root / info["video_path"].format(
            episode_index=0, episode_chunk=0, video_key=key
        )
        cap = cv2.VideoCapture(str(path))
        try:
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"cannot decode recorded initialization frame: {path}")
            images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
    sample = observation(states[0], *images)
    if not task.seed_replay:
        return [
            dict(
                observations=sample,
                actions=states[0],
                rewards=0.0,
                masks=0.0,
                dones=True,
                is_hil=False,
                is_success=False,
            )
        ]
    if not task.synthetic_validation:
        raise ValueError("unlabelled SFT demonstrations cannot seed online replay")
    # Software-only fixtures exercise learner gradients, never task success.
    count = max(64, task.validation_frames)
    return [
        dict(
            observations={
                k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in sample.items()
            },
            actions=states[0] + np.float32(0.005 * np.sin(i / 10)),
            rewards=float(i == count - 1),
            masks=float(i < count - 1),
            dones=i == count - 1,
            is_hil=False,
            is_success=True,
            episode_success=True,
            episode_human_assisted=False,
            vla_eligible=True,
        )
        for i in range(count)
    ]

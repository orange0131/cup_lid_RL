"""One reviewed, closed 30 Hz RTC log per immutable replay object."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
import tempfile

import numpy as np
from .setup import IDENTITY, LOCAL

PROMPTS = (
    "Put on the lids and press them firmly into place",
    "Shake the tea",
    "Set down the cup and return both hands to their starting positions",
)
SOURCES = ("policy", "human", "hold", "resume", "end")


def read(path):
    return json.loads(path.read_text())


def frames(rows):
    x, u, modes, stamps = [], [], [], []
    for row in rows:
        if row["event"] != "frame":
            continue
        mode = SOURCES.index(row["source"])
        stage = PROMPTS.index(row["prompt"])
        x.append([*row["measured"], *np.eye(3)[stage]])
        u.append(row["command"])
        modes.append(mode)
        stamps.append(row["target_ros_stamp_ns"])
    return dict(
        x=np.asarray(x, np.float32),
        u=np.asarray(u, np.float32),
        source=np.asarray(modes, np.uint8),
        stamp=np.asarray(stamps, np.int64),
    )


def validate(data):
    n = len(data["x"])
    if not (
        2 <= n <= 3700
        and data["x"].shape == (n, 61)
        and data["u"].shape == (n, 58)
        and data["source"].shape == data["stamp"].shape == (n,)
        and np.isfinite(data["x"]).all()
        and np.isfinite(data["u"]).all()
        and np.isin(data["source"], np.arange(len(SOURCES))).all()
        and (np.diff(data["stamp"]) > 0).all()
        and data["stamp"][0] > 0
        and np.isin(data["source"], [0, 1]).any()
    ):
        raise ValueError("Invalid execution log")


def review(path, outcome, dest):
    if outcome == "discard":
        return None
    status = read(path / "ui_status.json")
    reports = list((path / "logs").glob("shutdown-*.json"))
    (trace,) = (path / "logs").glob("rtc-*")
    run = read(trace / "run.json")
    meta = read(path / "model_metadata.json")
    if not (
        status["phase"] == "finished"
        and not status["running"]
        and run["status"] == "COMPLETE"
        and run["completion"] in ("pedal_b", "timeout_120s", "commands_sent")
        and read(path / "recording.json")["status"] == "COMPLETE"
        and reports
        and all(read(p)["status"] == "PASS" for p in reports)
        and meta["train_rtc"]["record_sha256"] == IDENTITY
        and meta["dual_policy"]
        and outcome in ("success", "failure", "spill")
    ):
        raise ValueError("Episode incomplete, unconfirmed shutdown or wrong policy")
    with (trace / "control.jsonl").open() as f:
        data = frames(map(json.loads, f))
    validate(data)
    from .images import pack

    assisted = np.isin(data["source"], [1, 2, 3]).any()
    data.update(pack(path, data["stamp"]))
    if np.count_nonzero(data["source"][data["rgb_indices"]] <= 1) <= 8:
        raise ValueError("Insufficient aligned transitions")
    episode = hashlib.sha256((IDENTITY + trace.name).encode()).hexdigest()
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / (episode + ".npz")
    with tempfile.NamedTemporaryFile(dir=dest) as tmp:
        np.savez_compressed(
            tmp,
            **data,
            assisted=assisted,
            reward=dict(success=1.0, failure=0.0, spill=-1.0)[outcome],
            identity=IDENTITY,
            policy=meta["dual_policy"],
            episode=episode,
        )
        tmp.flush()
        file.hardlink_to(tmp.name)
    return file


def transitions(file):
    import cv2
    from .model import FIELDS

    with np.load(file, allow_pickle=False) as archive:
        d = dict(archive)
    validate(d)
    ids = d["rgb_indices"]
    stamps = d["stamp"]
    offsets = d["offsets"]
    assisted = bool(np.isin(d["source"], [1, 2, 3]).any())
    if not (
        d["identity"].item() == IDENTITY
        and d["episode"].item() == file.stem
        and d["reward"].item() in (-1, 0, 1)
        and assisted == bool(d["assisted"])
        and len(ids) > 8
        and np.array_equal(ids, np.arange(ids[0], len(stamps)))
        and ids[0] >= 0
        and d["rgb_ns"].shape == (len(ids), 3)
        and offsets.shape == (3 * len(ids) + 1,)
        and offsets[0] == 0
        and offsets[-1] == len(d["jpeg"])
        and (np.diff(offsets) > 0).all()
    ):
        raise ValueError("Invalid reviewed EXPO replay")
    ages = stamps[ids, None] - d["rgb_ns"]
    if ages.min() < 0 or ages.max() > 200_000_000:
        raise ValueError("Invalid RGB time alignment")
    valid = np.flatnonzero(d["source"][ids] <= 1)
    if len(valid) <= 8:
        raise ValueError("Short replay")
    success = d["reward"].item() == 1
    for row in valid:
        i = ids[row]
        obs = {"observation/state": d["x"][i, :58], "prompt": PROMPTS[d["x"][i, 58:].argmax()]}
        for j, key in enumerate(FIELDS):
            lo, hi = offsets[row * 3 + j : row * 3 + j + 2]
            bgr = cv2.imdecode(d["jpeg"][lo:hi], cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != (224, 224, 3):
                raise ValueError("Invalid camera frame")
            obs[key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        done = row == valid[-1]
        yield dict(
            observations=obs,
            actions=d["u"][i],
            rewards=float(d["reward"]) if done else 0.0,
            masks=float(not done),
            dones=done,
            is_hil=bool(d["source"][i] == 1),
            is_success=success,
            episode_success=success,
            episode_human_assisted=assisted,
            vla_eligible=success and not assisted,
        )


def collection_progress(dest):
    count = sum(
        1
        for p in dest.glob("*.npz")
        if re.fullmatch("[0-9a-f]{64}", p.stem) and p.is_file() and not p.is_symlink()
    )
    batches, pending = divmod(count, 10)
    return f"本机已保留 {count} 轮，已凑齐 {batches} 批，下一批 {pending}/10 轮。"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episode", type=Path)
    p.add_argument("decision", choices=["success", "failure", "spill", "discard"])
    args = p.parse_args()
    dest = LOCAL / "accepted"
    print(review(args.episode, args.decision, dest) or "Discarded, no replay")
    print(collection_progress(dest), file=sys.stderr)

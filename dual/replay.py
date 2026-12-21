"""One reviewed, closed 30 Hz RTC log per immutable replay object."""

import argparse
import hashlib
import json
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
    episode = hashlib.sha256((IDENTITY + trace.name).encode()).hexdigest()
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / (episode + ".npz")
    with tempfile.NamedTemporaryFile(dir=dest) as tmp:
        np.savez_compressed(
            tmp,
            **data,
            reward=dict(success=1.0, failure=0.0, spill=-1.0)[outcome],
            identity=IDENTITY,
            policy=meta["dual_policy"],
            episode=episode,
        )
        tmp.flush()
        file.hardlink_to(tmp.name)
    return file


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episode", type=Path)
    p.add_argument("decision", choices=["success", "failure", "spill", "discard"])
    args = p.parse_args()
    print(review(args.episode, args.decision, LOCAL / "accepted") or "Discarded, no replay")

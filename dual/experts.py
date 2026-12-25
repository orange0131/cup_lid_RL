"""Sharpa expert supervision in the 14999 recording order, separate from RL replay."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from single_franka.expert_data import SuccessExpertPool, episode_paths
from .model import contract, PROMPTS, FIELDS
from .setup import IDENTITY
from .replay import lid_length, REWARD_VERSION

VIDEO_KEYS = tuple(f"observation.images.cam{i}" for i in range(3))


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]


def select(checkpoint, roots, ids=None):
    plan = contract(checkpoint)
    facts = plan["config"]["dataset"]["inspection"]["facts"]
    candidates = {}
    for root in roots:
        root = Path(root)
        meta = root / "meta"
        info = json.loads((meta / "info.json").read_text())
        tasks = lines(meta / "tasks.jsonl")
        features = info["features"]
        if not (
            info["codebase_version"] == "v2.1"
            and info["fps"] == 30
            and info["robot_type"] == "dual_fr3_sharpa"
            and features["observation.state"]["names"] == facts["state_names"]
            and features["action"]["names"] == facts["action_names"]
            and {row["task_index"]: row["task"] for row in tasks} == dict(enumerate(PROMPTS))
        ):
            raise ValueError(f"Dataset contract mismatch at {root}")
        rows = lines(meta / "episodes.jsonl")
        if len(rows) != info["total_episodes"] or len({e["episode_index"] for e in rows}) != len(
            rows
        ):
            raise ValueError(f"Incomplete demonstration list at {root}")
        for ep in rows:
            key = ep["source_recording_id"]
            if key in candidates or ep["length"] < 50 or not isinstance(ep["source_start_ns"], int):
                raise ValueError("Invalid or duplicate expert recording")
            paths = [str(root / x) for x in episode_paths(info, ep["episode_index"], VIDEO_KEYS)]
            candidates[key] = dict(
                id=key,
                start=ep["source_start_ns"],
                end=ep["source_end_ns"],
                length=ep["length"],
                index=ep["episode_index"],
                paths=paths,
            )
    selected = (
        sorted(candidates.values(), key=lambda x: (x["start"], x["id"]))[-20:]
        if ids is None
        else [candidates[i] for i in ids]
    )
    if len(selected) != 20 or len({s["id"] for s in selected}) != 20:
        raise ValueError("Exactly 20 distinct confirmed demonstrations required")
    for ep in selected:
        ep["bytes"] = [Path(p).stat().st_size for p in ep["paths"]]
        ep["mtime_ns"] = [Path(p).stat().st_mtime_ns for p in ep["paths"]]
    return dict(
        identity=IDENTITY,
        episodes=selected,
        cameras=list(VIDEO_KEYS),
        horizon=50,
        reward_version=REWARD_VERSION,
    )


def episode(plan, ep):
    import pyarrow.parquet as pq

    t = pq.read_table(ep["paths"][0])
    n = ep["length"]
    v = plan["vectors"]
    x = np.asarray(t["observation.state"].to_pylist(), np.float32)[:, v["state_indices"]["116"]]
    u = np.asarray(t["action"].to_pylist(), np.float32)[:, v["action_indices"]]
    stage = t["task_index"].to_numpy()
    stamps = t["source_timestamp_ns"].to_numpy()
    if not (
        x.shape == u.shape == (n, 58)
        and np.isfinite(x).all()
        and np.isfinite(u).all()
        and np.array_equal(t["frame_index"].to_numpy(), np.arange(n))
        and np.all(t["episode_index"].to_numpy() == ep["index"])
        and np.allclose(np.diff(t["timestamp"].to_numpy()), 1 / 30, atol=1e-4)
        and stamps[0] == ep["start"]
        and stamps[-1] == ep["end"]
        and np.all(np.diff(stamps) > 0)
        and set(stage.tolist()) == {0, 1, 2}
        and np.array_equal(stage, t["stage_index"].to_numpy())
    ):
        raise ValueError(f"Invalid demonstration {ep['id']}")
    end = lid_length(stage)
    if end < 50:
        raise ValueError(f"Too few lid frames in {ep['id']}")
    return x[:end], u[:end], stage[:end]


class Experts(SuccessExpertPool):
    def __init__(self, plan, manifest, actor, seed=42):
        self.rng = np.random.default_rng(seed)
        self.actor = actor
        self.episodes = []

        def decode(ep):
            x, u, stage = episode(plan, ep)
            images = [
                self._read_video(p, ep["length"], 30)[: len(x)].copy() for p in ep["paths"][1:]
            ]
            return x, u, stage, images

        with ThreadPoolExecutor(max_workers=4) as readers:
            for ep, data in zip(
                manifest["episodes"], readers.map(decode, manifest["episodes"]), strict=True
            ):
                self.episodes.append(data)
                print("Decoded expert", len(self.episodes), ep["id"], flush=True)

        self._ends = np.cumsum([len(x) - 49 for x, _, _, _ in self.episodes])
        self.size = int(self._ends[-1])

    def _sample_window(self, index):
        i = int(np.searchsorted(self._ends, index, side="right"))
        t = int(index - (self._ends[i - 1] if i else 0))
        x, u, stage, images = self.episodes[i]
        raw = {
            "observation/state": x[t],
            "prompt": PROMPTS[stage[t]],
            "actions": u[t : t + 50],
            **{k: im[t] for k, im in zip(FIELDS, images, strict=True)},
        }
        out = self.actor.input_model_transforms(self.actor.input_transforms(raw))
        out["image"] = {k: a.astype(np.float32) / 127.5 - 1 for k, a in out["image"].items()}
        for key in ("state", "actions"):
            out[key] = np.asarray(out[key], np.float32)
        return out

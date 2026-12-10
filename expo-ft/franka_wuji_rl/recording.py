"""Portable, non-pickle episode archives. Disk work happens between episodes."""
from dataclasses import asdict
import json
from pathlib import Path
import os

import numpy as np

from .types import CAMERAS, Episode, Observation, RewardContext, Transition, Verdict


def save_episode(directory, episode: Episode):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not episode.transitions or Path(episode.episode_id).name != episode.episode_id:
        raise ValueError("nonempty episode and a simple episode id required")
    path = directory / f"{episode.episode_id}.npz"
    if path.exists():
        raise FileExistsError(path)
    ts = episode.transitions
    observations = [ts[0].context.before, *(t.context.after for t in ts)]
    manifest = {
        "version": 1, "episode_id": episode.episode_id,
        "observations": [{"instruction": o.instruction, "clock_id": o.clock_id} for o in observations],
        "transitions": [{"verdict": asdict(t.verdict), "policy_version": t.policy_version,
                         "chunk_id": t.chunk_id, "chunk_index": t.chunk_index,
                         "started_ns": t.started_ns, "finished_ns": t.finished_ns,
                         "is_hil": t.is_hil, "metadata": t.metadata} for t in ts],
    }
    arrays = {
        "manifest": np.asarray(json.dumps(manifest, ensure_ascii=False)),
        "joints": np.stack([o.joints for o in observations]),
        "state_time": np.array([o.state_time for o in observations]),
        "actions": np.stack([t.context.action for t in ts]),
        "proposed_actions": np.stack([t.proposed_action for t in ts]),
    }
    for camera in CAMERAS:
        arrays[f"images/{camera}"] = np.stack([o.images[camera] for o in observations])
        arrays[f"image_times/{camera}"] = np.array([o.image_times[camera] for o in observations])
    temporary = path.with_suffix(".npz.tmp")
    try:
        with temporary.open("xb") as output:
            np.savez_compressed(output, **arrays)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_episode(path):
    with np.load(path, allow_pickle=False) as data:
        manifest = json.loads(str(data["manifest"]))
        if manifest["version"] != 1:
            raise ValueError("unsupported episode format")
        observations = [Observation(
            data["joints"][i].copy(), {k: data[f"images/{k}"][i].copy() for k in CAMERAS},
            float(data["state_time"][i]), {k: float(data[f"image_times/{k}"][i]) for k in CAMERAS},
            meta["instruction"], meta["clock_id"],
        ) for i, meta in enumerate(manifest["observations"])]
        transitions = []
        for i, metadata in enumerate(manifest["transitions"]):
            metadata = dict(metadata)
            verdict = Verdict(**metadata.pop("verdict"))
            context = RewardContext(manifest["episode_id"], i, observations[i], data["actions"][i].copy(), observations[i + 1])
            transitions.append(Transition(context, data["proposed_actions"][i].copy(), verdict, **metadata))
        return Episode(manifest["episode_id"], tuple(transitions))


def append_metrics(path, event, **values):
    with Path(path).open("a") as output:
        output.write(json.dumps({"event": event, **values}, ensure_ascii=False, allow_nan=False) + "\n")

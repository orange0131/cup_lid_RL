"""Read-only success demonstrations for VLA supervision, separate from RL replay."""

import hashlib
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .schema import CAMERAS, FIELDS, JOINTS, PROMPT, letterbox


def validate_mix(
    settings, *, batch_size, offline_ratio, actor_success_only, model_cls, seed_replay
):
    if settings is None or not settings.get("enabled", False):
        return None
    settings = dict(settings)
    if type(settings["latest_episodes"]) is not int or settings["latest_episodes"] < 1:
        raise ValueError("VLA expert latest_episodes must be a positive integer")
    if (
        batch_size != 64
        or settings["expert_batch_size"] != 16
        or settings["online_success_batch_size"] != 48
    ):
        raise ValueError(
            "VLA expert experiment requires batch 16 expert + 48 online success"
        )
    if (
        offline_ratio != 0
        or not actor_success_only
        or model_cls != "EXPOLearner"
        or seed_replay
    ):
        raise ValueError(
            "VLA experts require online-only RL replay, EXPOLearner, and actor_success_only"
        )
    return settings


def _json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select_latest(root, *, count=50, horizon=50, model_contract=None):
    root = Path(root).resolve()
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v2.1" or info.get("fps") != 20:
        raise ValueError("expert pool requires 20 Hz LeRobot v2.1")
    for key in ("observation.state", "action"):
        feature = info["features"][key]
        if feature["shape"] != [7] or feature["names"] != [
            n + ".position" for n in JOINTS
        ]:
            raise ValueError("expert dataset joint order mismatch")
    tasks = _json_lines(root / "meta/tasks.jsonl")
    if not tasks or any(task["task"] != PROMPT for task in tasks):
        raise ValueError("expert instruction differs from the deployed task")
    episodes = _json_lines(root / "meta/episodes.jsonl")
    ids = [episode["episode_index"] for episode in episodes]
    if len(ids) != len(set(ids)) or len(episodes) != info["total_episodes"]:
        raise ValueError("expert episode metadata is incomplete or duplicated")
    if count < 1 or len(episodes) < count or horizon < 1:
        raise ValueError("not enough expert episodes or invalid horizon")
    if any(not isinstance(ep.get("source_start_ns"), int) for ep in episodes):
        raise ValueError("expert recency requires source_start_ns, never file mtime")
    selected = sorted(
        episodes, key=lambda ep: (ep["source_start_ns"], ep["episode_index"])
    )[-count:]
    files = []
    for episode in selected:
        if episode["length"] < horizon:
            raise ValueError("expert episode is shorter than the full VLA horizon")
        paths = episode_paths(info, episode["episode_index"])
        for relative in paths:
            stat = (root / relative).stat()
            files.append(
                dict(path=relative, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            )
    return dict(
        version="cap_vla_success_experts_v1",
        dataset_root=str(root),
        selection="source_start_ns_then_episode_index",
        episodes=selected,
        metadata_sha256={
            name: hashlib.sha256((root / "meta" / name).read_bytes()).hexdigest()
            for name in ("info.json", "episodes.jsonl", "tasks.jsonl")
        },
        source_files=files,
        horizon=horizon,
        total_frames=sum(ep["length"] for ep in selected),
        eligible_windows=sum(ep["length"] - horizon + 1 for ep in selected),
        success_provenance="user_confirmed_successful_demonstrations",
        label_semantics="absolute_next_measured_joint_state; SFT supervision only",
        model_contract=model_contract,
    )


def select_sharpa_latest(
    roots, checkpoint, *, count=20, horizon=50, model_contract=None
):
    from .sharpa_model import read_contract

    contract = read_contract(checkpoint)
    cameras = ("observation.images.cam0", "observation.images.cam1")
    identity = json.loads(
        (contract.checkpoint / "deployment_identity.json").read_text()
    )
    facts = identity["run_metadata"]["pi05-plan.json"]["config"]["dataset"][
        "inspection"
    ]["facts"]
    candidates, sources = [], {}
    recordings = set()
    for location in roots:
        root = Path(location).resolve()
        info = json.loads((root / "meta/info.json").read_text())
        if (info.get("codebase_version"), info.get("fps"), info.get("robot_type")) != (
            "v2.1",
            30,
            "left_fr3_sharpa",
        ):
            raise ValueError(
                "Sharpa experts require 30 Hz left_fr3_sharpa LeRobot v2.1"
            )
        for key, dim, names in (
            ("observation.state", 58, facts["state_names"]),
            ("action", 29, facts["action_names"]),
        ):
            feature = info["features"][key]
            if feature["shape"] != [dim] or feature["names"] != names:
                raise ValueError(
                    "Sharpa expert measured-state / command order mismatch"
                )
        tasks = _json_lines(root / "meta/tasks.jsonl")
        if not tasks or any(t["task"] != contract.prompt for t in tasks):
            raise ValueError("Sharpa expert prompt differs from checkpoint")
        episodes = _json_lines(root / "meta/episodes.jsonl")
        if len(episodes) != info["total_episodes"] or len(
            {e["episode_index"] for e in episodes}
        ) != len(episodes):
            raise ValueError("incomplete or duplicate Sharpa episode metadata")
        sources[str(root)] = dict(
            metadata_sha256={
                name: hashlib.sha256((root / "meta" / name).read_bytes()).hexdigest()
                for name in ("info.json", "episodes.jsonl", "tasks.jsonl")
            },
            source_files=[],
        )
        for ep in episodes:
            if type(ep.get("source_start_ns")) is not int or ep.get("tasks") != [
                contract.prompt
            ]:
                raise ValueError("Sharpa expert capture time/task missing")
            recording = ep["source_recording_id"]
            if recording in recordings:
                raise ValueError("duplicate recording across Sharpa expert sources")
            recordings.add(recording)
            candidates.append({**ep, "dataset_root": str(root)})
    if count < 1 or horizon < 1 or len(candidates) < count:
        raise ValueError("not enough Sharpa expert episodes")
    selected = sorted(
        candidates, key=lambda ep: (ep["source_start_ns"], ep["source_recording_id"])
    )[-count:]
    for ep in selected:
        root = Path(ep["dataset_root"])
        info = json.loads((root / "meta/info.json").read_text())
        if ep["length"] < horizon:
            raise ValueError("Sharpa expert is shorter than a full VLA window")
        for path in episode_paths(info, ep["episode_index"], cameras):
            stat = (root / path).stat()
            sources[str(root)]["source_files"].append(
                dict(path=path, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            )
    return dict(
        version="sharpa_vla_success_experts_v1",
        sources=sources,
        episodes=selected,
        selection="source_start_ns_then_recording_id",
        horizon=horizon,
        fps=30,
        state_dim=58,
        action_dim=29,
        cameras=list(cameras),
        prompt=contract.prompt,
        total_frames=sum(ep["length"] for ep in selected),
        eligible_windows=sum(ep["length"] - horizon + 1 for ep in selected),
        success_provenance="user_confirmed_successful_demonstrations",
        label_semantics="raw_SFT_arm_position_and_hand_command; arm-only delta; VLA only",
        model_contract=model_contract,
    )


def episode_paths(info, episode_index, cameras=CAMERAS):
    values = dict(
        episode_index=episode_index, episode_chunk=episode_index // info["chunks_size"]
    )
    return [
        info["data_path"].format(**values),
        *[info["video_path"].format(**values, video_key=key) for key in cameras],
    ]


def bind_expert_contract(checkpoint_dir, manifest, settings, *, resuming):
    path = Path(checkpoint_dir) / "vla_experts.json"
    expected = None if manifest is None else dict(selection=manifest, mix=settings)
    saved = json.loads(path.read_text()) if path.exists() else None
    if resuming and saved != expected:
        raise ValueError(
            "VLA expert selection/mix differs from this run; start a new EXPO_RUN_NAME. "
            "Resume requires the same expert sources, normalization, and 16/48 mix."
        )
    if not resuming:
        path.write_text(json.dumps(expected, indent=2) + "\n")


class SuccessExpertPool:
    """Stores two uint8 RGB views and raw SFT labels; never creates transitions."""

    def __init__(self, manifest, train_config, *, seed=42):
        from openpi import transforms
        import pyarrow.parquet as pq

        self.manifest = manifest
        self.horizon = train_config.model.action_horizon
        if self.horizon != manifest["horizon"]:
            raise ValueError("expert horizon differs from the SFT model")
        self.rng = np.random.default_rng(seed)
        sharpa = manifest["version"] == "sharpa_vla_success_experts_v1"
        self.prompt = manifest.get("prompt", PROMPT)
        fps = manifest.get("fps", 20)
        state_dim, action_dim = (
            manifest.get("state_dim", 7),
            manifest.get("action_dim", 7),
        )
        sources = (
            manifest["sources"] if sharpa else {manifest["dataset_root"]: manifest}
        )
        for location, entry in sources.items():
            root = Path(location)
            for name, checksum in entry["metadata_sha256"].items():
                if (
                    hashlib.sha256((root / "meta" / name).read_bytes()).hexdigest()
                    != checksum
                ):
                    raise ValueError("expert metadata changed after selection")
            for source in entry["source_files"]:
                stat = (root / source["path"]).stat()
                if (stat.st_size, stat.st_mtime_ns) != (
                    source["size"],
                    source["mtime_ns"],
                ):
                    raise ValueError("expert source changed after selection")
        data = train_config.data.create(train_config.assets_dirs, train_config.model)
        expected_mask = (True,) * 7 + ((False,) * 22 if sharpa else ())
        if tuple(getattr(train_config.data, "delta_action_mask", ())) != expected_mask:
            raise ValueError(
                "expert pool delta mask differs from the pinned SFT recipe"
            )
        self._transform = transforms.compose(
            [
                *data.repack_transforms.inputs,
                *data.data_transforms.inputs,
                transforms.Normalize(
                    data.norm_stats, use_quantiles=data.use_quantile_norm
                ),
                *data.model_transforms.inputs,
            ]
        )
        self.episodes = []
        for i, episode in enumerate(manifest["episodes"]):
            root = Path(episode["dataset_root"] if sharpa else manifest["dataset_root"])
            info = json.loads((root / "meta/info.json").read_text())
            paths = episode_paths(
                info, episode["episode_index"], manifest.get("cameras", CAMERAS)
            )
            table = pq.read_table(root / paths[0])
            n = episode["length"]
            states = np.asarray(table["observation.state"].to_pylist(), np.float32)
            actions = np.asarray(table["action"].to_pylist(), np.float32)
            if (
                states.shape != (n, state_dim)
                or actions.shape != (n, action_dim)
                or not np.isfinite(states).all()
                or not np.isfinite(actions).all()
            ):
                raise ValueError(
                    f"invalid expert state/actions in episode {episode['episode_index']}"
                )
            if not sharpa and not np.allclose(
                actions[:-1], states[1:], rtol=0, atol=1e-6
            ):
                raise ValueError(
                    "expert labels no longer match the verified next-state SFT semantics"
                )
            np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(n))
            np.testing.assert_array_equal(
                table["episode_index"].to_numpy(), np.full(n, episode["episode_index"])
            )
            np.testing.assert_allclose(
                np.diff(table["timestamp"].to_numpy()), 1 / fps, rtol=0, atol=1e-4
            )
            source_times = table["source_timestamp_ns"].to_numpy()
            if (
                np.any(np.diff(source_times) <= 0)
                or source_times[0] != episode["source_start_ns"]
                or source_times[-1] != episode["source_end_ns"]
            ):
                raise ValueError(
                    "expert source timestamps differ from episode metadata"
                )
            images = [self._read_video(root / path, n, fps) for path in paths[1:]]
            self.episodes.append(dict(states=states, actions=actions, images=images))
            if (i + 1) % 10 == 0 or i + 1 == len(manifest["episodes"]):
                logging.info(
                    "VLA expert pool decoded %d/%d episodes",
                    i + 1,
                    len(manifest["episodes"]),
                )
        self._ends = np.cumsum(
            [len(ep["states"]) - self.horizon + 1 for ep in self.episodes]
        )
        self.size = int(self._ends[-1])
        if self.size != manifest["eligible_windows"]:
            raise ValueError("expert window count differs from selection")
        self.image_bytes = sum(
            image.nbytes for ep in self.episodes for image in ep["images"]
        )
        logging.info(
            "VLA experts ready: %d episodes, %d full H=%d windows, %.2f GiB RGB; VLA only",
            len(self.episodes),
            self.size,
            self.horizon,
            self.image_bytes / 2**30,
        )

    @staticmethod
    def _read_video(path, count, fps=20):
        cap = cv2.VideoCapture(str(path))
        images = np.empty((count, 224, 224, 3), np.uint8)
        try:
            if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.01:
                raise ValueError(f"expert video must decode at {fps} Hz: {path}")
            for i in range(count):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"expert video missing frame {i}: {path}")
                images[i] = letterbox(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if cap.read()[0]:
                raise ValueError(
                    f"expert video has more frames than its labels: {path}"
                )
        finally:
            cap.release()
        return images

    def _sample_window(self, index):
        if not 0 <= index < self.size:
            raise IndexError(index)
        episode_id = int(np.searchsorted(self._ends, index, side="right"))
        offset = int(index - (self._ends[episode_id - 1] if episode_id else 0))
        episode = self.episodes[episode_id]
        raw = {
            "observation/state": episode["states"][offset].copy(),
            "prompt": self.prompt,
            **{
                field: image[offset]
                for field, image in zip(FIELDS, episode["images"], strict=True)
            },
            # DeltaActions mutates labels; always copy, with the same originating q[t].
            "actions": episode["actions"][offset : offset + self.horizon].copy(),
        }
        result = self._transform(raw)
        for key in ("state", "actions"):
            result[key] = np.asarray(result[key], np.float32)
        result["image"] = {
            key: image.astype(np.float32) / 127.5 - 1.0
            for key, image in result["image"].items()
        }
        return result

    def sample(self, batch_size):
        import jax

        if batch_size < 1:
            raise ValueError("positive expert batch size required")
        samples = [
            self._sample_window(int(index))
            for index in self.rng.integers(self.size, size=batch_size)
        ]
        return jax.tree.map(lambda *values: np.stack(values), *samples)

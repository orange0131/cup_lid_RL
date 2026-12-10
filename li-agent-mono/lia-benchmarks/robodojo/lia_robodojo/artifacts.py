"""Fail closed on incomplete or mixed native runs; preserve native score units."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from .results import read_json, normalize_native, validate_exclusions
from .contracts import CAMERAS, native_action
from lia_workbench.record.trials import read_record
from lia_workbench.record.media import inspect_video
from .scoring import NativePartialScore, NativeSuccess, recorded_outcome


def validate_run(run_dir: str | Path) -> dict:
    directory = Path(run_dir)
    manifest = read_json(directory / "manifest.json")
    if (
        manifest["schema_version"] != 1
        or manifest.get("worker_exit_code") != 0
        or manifest.get("status") != "completed"
    ):
        raise ValueError("run did not complete with a verified clean worker exit")
    required = (
        "run_id",
        "model_reference",
        "task",
        "benchmark_seed",
        "source",
        "bridge",
        "runtime",
        "synthetic",
    )
    if any(k not in manifest for k in required):
        raise ValueError("run identity is incomplete")
    requested, completed = (
        manifest["requested_layout_ids"],
        manifest["completed_layout_ids"],
    )
    validate_exclusions(
        requested,
        completed,
        manifest.get("exclusions", []),
        manifest.get("replacements", []),
    )
    native_dir = directory / "native"
    for name in ("resolved-config.json", "source.json"):
        if not (native_dir / name).is_file():
            raise ValueError(f"missing native provenance {name}")
    if read_json(native_dir / "source.json") != manifest["source"]:
        raise ValueError(
            "native artifacts and manifest use different upstream or asset versions"
        )
    if (
        not manifest.get("workers")
        or manifest["workers"][-1]["disposition"] != "completed"
    ):
        raise ValueError("run has no completed worker session")
    for worker in manifest["workers"]:
        if (
            worker["disposition"] not in ("completed", "native_layout_excluded")
            or not (directory / worker["log"]).is_file()
        ):
            raise ValueError("worker session or diagnostic artifact is incomplete")
        if worker["disposition"] == "completed" and worker["exit_code"] != 0:
            raise ValueError("completed worker session did not exit cleanly")
    episodes = normalize_native(read_json(native_dir / "_result.json"), completed)
    paths = sorted((directory / "records").glob("*.json"))
    if len(paths) != len(episodes):
        raise ValueError("TrialRecord count differs from native episode count")
    by_layout = {}
    checked_frames = set()
    resolved = read_json(native_dir / "resolved-config.json")
    if not manifest["synthetic"] and (
        resolved["eval_cfg"]["task_name"] != manifest["task"]
        or resolved["eval_cfg"]["seed"] != manifest["benchmark_seed"]
    ):
        raise ValueError("resolved native task or seed differs from the run identity")
    for path in paths:
        record = read_record(path)
        outcome = recorded_outcome(record)
        if any(outcome.get(k) != manifest[k] for k in required):
            raise ValueError(
                "TrialRecord belongs to a different run, model, task, seed or source revision"
            )
        layout = outcome["layout_id"]
        if layout in by_layout:
            raise ValueError("duplicate TrialRecord layout")
        if record.seed != outcome["reset"]["inspect_seed"]:
            raise ValueError(
                "Inspect derived seed was replaced with a native layout ID"
            )
        if outcome["reset"]["layout_id"] != layout:
            raise ValueError("reset and terminal layout IDs differ")
        if not (native_dir / "layouts" / f"{layout}.json").is_file():
            raise ValueError("missing saved layout artifact")
        if not manifest["synthetic"]:
            from .configuration import file_hash

            if (
                file_hash(native_dir / "layouts" / f"{layout}.json")
                != outcome["reset"]["sha256"]
            ):
                raise ValueError("saved layout artifact differs from the reset layout")
        for index, step in enumerate(record.steps):
            native_action(
                step.action.data,
                manifest["embodiment"]["low"],
                manifest["embodiment"]["high"],
            )
            step_outcome = step.result.info["robodojo"]
            if (
                step.t != index
                or step_outcome["policy_actions"] != index + 1
                or step_outcome["layout_id"] != layout
            ):
                raise ValueError(
                    "TrialRecord action order or native action count is inconsistent"
                )
            if any(step_outcome.get(k) != manifest[k] for k in required):
                raise ValueError(
                    "a TrialRecord transition belongs to a different run or version"
                )
            if bool(step_outcome["complete"]) != (index == len(record.steps) - 1):
                raise ValueError(
                    "native episode terminated before the recorded final action"
                )
            for observation, refs in (
                (step.observation, step.image_refs),
                (step.result.observation, step.result_image_refs),
            ):
                if set(observation.extra) != {"clock", "state_sources"}:
                    raise ValueError(
                        "undeclared information leaked into the policy observation"
                    )
                if set(refs or {}) != set(CAMERAS) or set(
                    observation.image_times
                ) != set(CAMERAS):
                    raise ValueError("missing Inspect camera frames or timestamps")
                if not math.isfinite(observation.state_time) or any(
                    t != observation.state_time
                    for t in observation.image_times.values()
                ):
                    raise ValueError(
                        "native camera and state sample times are not aligned"
                    )
                for ref in refs.values():
                    path = Path(ref.path).resolve()
                    if (
                        not path.is_relative_to(directory.resolve())
                        or not path.is_file()
                    ):
                        raise ValueError(
                            "missing Inspect media sidecar or path outside this run"
                        )
                    if path not in checked_frames:
                        image = np.load(path, mmap_mode="r", allow_pickle=False)
                        if (
                            image.dtype != np.uint8
                            or image.ndim != 3
                            or image.shape[-1] != 3
                        ):
                            raise ValueError("Inspect media is not RGB uint8 HWC")
                        if (
                            list(image.shape)
                            != manifest["embodiment"]["cameras"][ref.camera]
                        ):
                            raise ValueError(
                                "Inspect media differs from the declared camera resolution"
                            )
                        checked_frames.add(path)
        by_layout[layout] = (record, outcome)
    for episode in episodes:
        record, outcome = by_layout.get(episode["layout_id"], (None, None))
        if (
            record is None
            or outcome["success"] != episode["success"]
            or not math.isclose(outcome["score"], episode["score"], abs_tol=1e-9)
        ):
            raise ValueError("native details and recorded Inspect outcome disagree")
        episode["inspect_score"] = NativePartialScore()(record, None).value
        episode["inspect_success"] = NativeSuccess()(record, None).value
        episode["inspect_seed"] = record.seed
        episode["policy_actions"] = len(record.steps)
        tag = "success" if episode["success"] else "fail"
        episode["videos"] = {}
        for camera in CAMERAS:
            video = native_dir / f"episode_{episode['episode']:07d}_{camera}_{tag}.mp4"
            if not video.is_file() or not video.stat().st_size:
                raise ValueError(f"missing native camera artifact: {video}")
            if manifest["synthetic"]:
                episode["videos"][camera] = {
                    "path": str(video),
                    "synthetic_placeholder": True,
                }
            else:
                episode["videos"][camera] = inspect_video(video)
        if not manifest["synthetic"] and any(
            int(v["nb_read_frames"]) < len(record.steps) + 1
            for v in episode["videos"].values()
        ):
            raise ValueError(
                "native videos omit recorded initial or action observations"
            )
    expected_videos = {
        Path(v["path"]).name for e in episodes for v in e["videos"].values()
    }
    if {p.name for p in native_dir.glob("episode_*.mp4")} != expected_videos:
        raise ValueError("native video episode identities do not match result details")
    return {
        "schema_version": 1,
        "run_id": manifest["run_id"],
        "model_reference": manifest["model_reference"],
        "bridge": manifest["bridge"],
        "runtime": manifest["runtime"],
        "scope": manifest["scope"],
        "synthetic": manifest["synthetic"],
        "episodes": episodes,
        "success_rate": sum(e["success"] for e in episodes) / len(episodes),
        "score": sum(e["score"] for e in episodes) / len(episodes),
    }

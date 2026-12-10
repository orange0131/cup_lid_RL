"""Build filtered LeRobot v2.1 data with original or next-state action targets.

Selection is defined on ORIGINAL neighboring frames, before any rows are removed.
The original dataset is read-only. Output is published only after validation.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ARM_INDICES = np.r_[0:6, 26:32]


def select_transitions(state, original_action, stationary_state_threshold=None, action_source="next-state"):
    if state.ndim != 2 or state.shape[1] != 52 or original_action.shape != (len(state), 12):
        raise ValueError("Expected source state (N,52) and action (N,12)")
    if not np.isfinite(state).all() or not np.isfinite(original_action).all():
        raise ValueError("Nonfinite source values")
    command_changed = np.any(original_action[1:] != original_action[:-1], axis=1)
    keep_mask = command_changed
    if stationary_state_threshold is not None:
        if not np.isfinite(stationary_state_threshold) or stationary_state_threshold < 0:
            raise ValueError("State threshold must be finite and nonnegative")
        state_step = np.max(np.abs(np.diff(state[:, ARM_INDICES].astype(np.float64), axis=0)), axis=1)
        # Retain motion even while the command remains constant.
        keep_mask = command_changed | (state_step > stationary_state_threshold)
    keep = np.flatnonzero(keep_mask)
    if action_source == "original":
        # Original labels exist at the terminal frame, so preserve it.
        keep = np.r_[keep, len(state) - 1] if len(state) else keep
        targets = original_action[keep]
    elif action_source == "next-state":
        targets = state[keep + 1][:, ARM_INDICES]
    else:
        raise ValueError(f"Unknown action source: {action_source}")
    return keep, state[keep][:, ARM_INDICES], targets


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def rewrite_video(src, dst, keep, source_length, fps, video_validation="full"):
    from lerobot.common.datasets.compute_stats import auto_downsample_height_width
    from lerobot.common.datasets.compute_stats import get_feature_stats
    from lerobot.common.datasets.compute_stats import sample_indices

    dst.parent.mkdir(parents=True, exist_ok=True)
    selected = {int(index): i for i, index in enumerate(keep)}
    sampled = set(sample_indices(len(keep)))
    samples = []
    with av.open(str(src)) as inp, av.open(str(dst), "w") as out:
        inp.streams.video[0].codec_context.thread_count = 1
        stream = out.add_stream("libx264", rate=fps)
        stream.width = inp.streams.video[0].width
        stream.height = inp.streams.video[0].height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 2
        stream.options = {"crf": "18", "preset": "veryfast"}
        decoded = 0
        for index, frame in enumerate(inp.decode(video=0)):
            decoded += 1
            if index not in selected:
                continue
            output_index = selected[index]
            if output_index in sampled:
                rgb = frame.to_ndarray(format="rgb24").transpose(2, 0, 1)
                samples.append(auto_downsample_height_width(rgb))
            encoded_frame = frame.reformat(width=stream.width, height=stream.height, format="yuv420p")
            encoded_frame.pts = output_index
            encoded_frame.time_base = Fraction(1, fps)
            for packet in stream.encode(encoded_frame):
                out.mux(packet)
        if decoded != source_length:
            raise ValueError(f"Source video length mismatch: {src}: {decoded} != {source_length}")
        for packet in stream.encode():
            out.mux(packet)
    with av.open(str(dst)) as check:
        if video_validation == "full":
            check.streams.video[0].codec_context.thread_count = 1
            count = 0
            for count, frame in enumerate(check.decode(video=0), start=1):
                if abs(float(frame.pts * frame.time_base) - (count - 1) / fps) > 1e-5:
                    raise ValueError(f"Output video timestamp mismatch: {dst} frame {count - 1}")
        else:
            count = check.streams.video[0].frames
        if count != len(keep):
            raise ValueError(f"Output video length mismatch: {dst}")
    stats = get_feature_stats(np.stack(samples), axis=(0, 2, 3), keepdims=True)
    return {k: v if k == "count" else np.squeeze(v / 255.0, axis=0) for k, v in stats.items()}


def convert_episode(job):
    from lerobot.common.datasets.compute_stats import compute_episode_stats
    from lerobot.common.datasets.utils import serialize_dict

    (
        source,
        output,
        info,
        entry,
        new_index,
        global_start,
        keep_list,
        state_threshold,
        action_source,
        video_validation,
    ) = job
    source, output = Path(source), Path(output)
    old_index = entry["episode_index"]
    keep = np.asarray(keep_list, dtype=np.int64)
    fmt = {"episode_chunk": old_index // info["chunks_size"], "episode_index": old_index}
    table = pq.read_table(source / info["data_path"].format(**fmt))
    original_state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    original_action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    expected_keep, state, action = select_transitions(original_state, original_action, state_threshold, action_source)
    np.testing.assert_array_equal(keep, expected_keep)
    result = table.take(pa.array(keep))
    replacements = {
        "observation.state": state,
        "action": action,
        "timestamp": np.arange(len(keep), dtype=np.float32) / info["fps"],
        "frame_index": np.arange(len(keep), dtype=np.int64),
        "episode_index": np.full(len(keep), new_index, dtype=np.int64),
        "index": np.arange(global_start, global_start + len(keep), dtype=np.int64),
    }
    for key, value in replacements.items():
        field = result.schema.field(key)
        array = (
            pa.array(value.tolist(), type=pa.list_(pa.float32(), value.shape[1]))
            if value.ndim == 2
            else pa.array(value, type=field.type)
        )
        result = result.set_column(result.schema.get_field_index(key), key, array)
    new_fmt = {"episode_chunk": new_index // info["chunks_size"], "episode_index": new_index}
    dest = output / info["data_path"].format(**new_fmt)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(result, dest)
    # Roundtrip verifies labels and frame selection, not only in-memory shapes.
    saved = pq.read_table(dest)
    np.testing.assert_array_equal(
        np.asarray(saved["action"].to_pylist(), dtype=np.float32),
        original_action[keep] if action_source == "original" else original_state[keep + 1][:, ARM_INDICES],
    )
    np.testing.assert_array_equal(
        np.asarray(saved["observation.state"].to_pylist(), dtype=np.float32), original_state[keep][:, ARM_INDICES]
    )
    numeric = {
        key: np.asarray(saved[key].to_pylist())
        for key, feature in info["features"].items()
        if feature["dtype"] != "video"
    }
    stats = compute_episode_stats(numeric, info["features"])
    for key, feature in info["features"].items():
        if feature["dtype"] != "video":
            continue
        src = source / info["video_path"].format(**fmt, video_key=key)
        dst = output / info["video_path"].format(**new_fmt, video_key=key)
        stats[key] = rewrite_video(src, dst, keep, len(table), info["fps"], video_validation)
    mapping = {
        "source_episode_index": old_index,
        "episode_index": new_index,
        "source_frame_indices": keep.tolist(),
        "action_source_frame_indices": (keep if action_source == "original" else keep + 1).tolist(),
        "source_rows": len(table),
        "retained_rows": len(keep),
        "dropped_unchanged_command_rows": len(table) - int(action_source == "next-state") - len(keep),
        "dropped_terminal_rows": int(action_source == "next-state"),
    }
    write_json(output / f"conversion/episodes/{new_index:06d}.json", mapping)
    return {"episode_index": new_index, "tasks": entry["tasks"], "length": len(keep)}, {
        "episode_index": new_index,
        "stats": serialize_dict(stats),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--stationary-state-threshold",
        type=float,
        default=None,
        help="Only remove unchanged-command transitions when max arm state change is at most this many radians.",
    )
    parser.add_argument("--action-source", choices=["original", "next-state"], default="next-state")
    parser.add_argument("--video-validation", choices=["full", "metadata"], default="full")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() or source == output:
        raise FileExistsError(f"Refusing to overwrite {output}")
    staging = output.with_name(output.name + ".building")
    staging.mkdir(parents=True, exist_ok=False)
    info = json.loads((source / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (source / "meta/episodes.jsonl").read_text().splitlines()]
    jobs = []
    total = 0
    skipped = []
    removed = 0
    for entry in episodes:
        i = entry["episode_index"]
        table = pq.read_table(
            source / info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i)
        )
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        keep, _, _ = select_transitions(state, action, args.stationary_state_threshold, args.action_source)
        removed += len(table) - int(args.action_source == "next-state") - len(keep)
        if len(keep) == 0:
            skipped.append(i)
            continue
        jobs.append(
            (
                str(source),
                str(staging),
                info,
                entry,
                len(jobs),
                total,
                keep.tolist(),
                args.stationary_state_threshold,
                args.action_source,
                args.video_validation,
            )
        )
        total += len(keep)
    summary = {
        "repo_id": args.repo_id,
        "source_root": str(source),
        "output_root": str(output),
        "source_info_sha256": hashlib.sha256((source / "meta/info.json").read_bytes()).hexdigest(),
        "source_episodes": len(episodes),
        "episodes": len(jobs),
        "source_frames": info["total_frames"],
        "frames": total,
        "removed_unchanged_original_action_frames": removed,
        "stationary_state_threshold_rad": args.stationary_state_threshold,
        "removed_terminal_frames": len(episodes) if args.action_source == "next-state" else 0,
        "skipped_empty_source_episodes": skipped,
        "state_indices": ARM_INDICES.tolist(),
        "action_definition": "original action[t]"
        if args.action_source == "original"
        else "original observation.state[t+1][arm_indices], before filtering",
        "drop_definition": (
            "all 12 original action[t] == original action[t+1], exact equality, within each episode"
            + (
                f" AND max(abs(arm_state[t+1] - arm_state[t])) <= {args.stationary_state_threshold} rad"
                if args.stationary_state_threshold is not None
                else ""
            )
        ),
        "time_definition": "retained frames compacted to 10 Hz; original source_timestamp_ns preserved",
        "video_encoding": "H.264 libx264 CRF 18 veryfast, original resolution, synchronized frame selection",
    }
    write_json(staging / "conversion/manifest.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(convert_episode, job): job[4] for job in jobs}
        for future in as_completed(futures):
            results.append(future.result())
            print(f"Completed {len(results)}/{len(jobs)} episodes (episode {futures[future]})", flush=True)
    results.sort(key=lambda value: value[0]["episode_index"])
    new_info = json.loads(json.dumps(info))
    new_info.update(
        total_episodes=len(jobs),
        total_frames=total,
        total_videos=len(jobs) * len([v for v in info["features"].values() if v["dtype"] == "video"]),
        total_chunks=(len(jobs) + info["chunks_size"] - 1) // info["chunks_size"],
        splits={"train": f"0:{len(jobs)}"},
    )
    names = [info["features"]["observation.state"]["names"][i] for i in ARM_INDICES]
    for key in ["observation.state", "action"]:
        new_info["features"][key].update(shape=[12], names=names)
    write_json(staging / "meta/info.json", new_info)
    (staging / "meta/episodes.jsonl").write_text("".join(json.dumps(r[0]) + "\n" for r in results))
    (staging / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(r[1]) + "\n" for r in results))
    shutil.copyfile(source / "meta/tasks.jsonl", staging / "meta/tasks.jsonl")
    write_json(
        staging / "conversion/verification.json",
        {
            "status": "passed",
            "action_labels_and_states": "exact source comparisons for every output row",
            "videos": "all output videos fully decoded; frame counts and timestamps verified"
            if args.video_validation == "full"
            else "output container frame counts checked; no extra full decode scan",
            "normalization": "LeRobot episode statistics recomputed; openpi norm_stats must be computed for this new dataset",
        },
    )
    staging.rename(output)
    print(f"Published {output}", flush=True)


if __name__ == "__main__":
    main()

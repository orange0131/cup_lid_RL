#!/usr/bin/env python3
"""Extract RTC jitter diagnostics from a live or finalized lia RRD.

The live recorder writes ``records.rrd.partial`` without a completion footer.
This reader intentionally consumes only complete ``/lia/batch`` boundaries and
ignores camera payloads, so it can be run while the client is still recording.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rerun.chunk import RrdReader

from lia_workbench.record.rrd import _entries, _rows, _value


JOINTS = [f"joint{i + 1}" for i in range(7)]
PERIOD = 0.05


def _partial_value(entries, path):
    """Decode a record while tolerating omitted image reference payloads."""
    if path not in entries:
        return None
    entry = entries[path]
    kind = entry["lia.kind"][0].as_py()
    if kind == "dict":
        result = {}
        for key in entry["lia.keys"][0].as_py():
            child = path + "/" + str(key).replace("/", "%2F")
            value = _partial_value(entries, child)
            if value is not None:
                result[key] = value
        return result
    if kind in ("list", "tuple"):
        values = [
            _partial_value(entries, path + "/" + str(i))
            for i in range(entry["lia.length"][0].as_py())
        ]
        return tuple(values) if kind == "tuple" else values
    if kind == "none":
        return None
    if kind == "str":
        return entry["TextDocument:text"][0].as_py()
    if kind == "array":
        return _value(entries, path)
    return entry["lia." + kind][0].as_py()


def _iter_complete_records(path):
    pending = {}
    count = 0
    stream = RrdReader(path).stream().filter(has_timeline="sequence", is_static=False)
    for sequence, entity, row in _rows(stream):
        # Camera buffers are the dominant part of the RRD and are not needed
        # for this diagnostic. Numeric state/action arrays remain included.
        if entity.startswith("/epochs/") or "/observation/images" in entity:
            continue
        if "lia.batch_end" not in row:
            pending.setdefault(sequence, []).append((entity, row))
            continue
        through = row["lia.batch_end"][0].as_py()
        while count < through:
            rows = pending.pop(count, None)
            if rows is None:
                raise RuntimeError(f"missing complete record {count}")
            entries = _entries(rows)
            record = _partial_value(entries, "/lia/records")
            if record is not None:
                yield record
            count += 1


def _as_array(value, shape=None):
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if shape is not None and array.shape != shape:
        return None
    return array


def _episode_ids(times):
    ids = np.zeros(len(times), dtype=int)
    if len(times) > 1:
        ids[1:] = np.cumsum(np.diff(times) > 10.0)
    return ids


def _interp_episode(source_t, source_y, target_t):
    result = np.full((len(target_t), 7), np.nan, dtype=float)
    if len(source_t) < 2:
        return result
    order = np.argsort(source_t)
    source_t = np.asarray(source_t)[order]
    source_y = np.asarray(source_y)[order]
    keep = np.r_[True, np.diff(source_t) > 1e-6]
    source_t, source_y = source_t[keep], source_y[keep]
    if len(source_t) < 2:
        return result
    inside = (target_t >= source_t[0]) & (target_t <= source_t[-1])
    for joint in range(7):
        result[inside, joint] = np.interp(
            target_t[inside], source_t, source_y[:, joint]
        )
    return result


def extract(path):
    observations = []
    samples = []
    inferences = {}
    submissions = {}
    status = {"records": 0, "inferences": 0, "submissions": 0, "samples": 0}
    for record in _iter_complete_records(path):
        status["records"] += 1
        data = record.get("data", {})
        event = data.get("event")
        recorded_t = float(record.get("recorded_at_ns", 0)) / 1e9
        if event == "expo_observation":
            obs = data.get("observation", {})
            state = _as_array(obs.get("state", {}).get("joint_pos"), (7,))
            state_t = obs.get("state_time")
            if state is not None and isinstance(state_t, (int, float)):
                observations.append((float(state_t), recorded_t, state))
        elif event == "pi05_inference" and data.get("status") == "succeeded":
            output = data.get("output", {})
            actions = _as_array(output.get("actions"), (50, 7))
            source_t = data.get("source_state_time_s")
            if actions is not None and isinstance(source_t, (int, float)):
                inference_id = data.get("inference_id")
                inferences[inference_id] = {
                    "source_t": float(source_t),
                    "actions": actions,
                    "duration_s": float(data.get("duration_s", np.nan)),
                }
                status["inferences"] += 1
        elif event == "trajectory_submission_started":
            inference_id = data.get("inference_id")
            positions = _as_array(data.get("positions"))
            times = _as_array(data.get("time_from_start_s"))
            if (
                inference_id in inferences
                and positions is not None
                and positions.ndim == 2
                and positions.shape[1] == 7
                and times is not None
                and len(times) == len(positions)
            ):
                submissions[inference_id] = {
                    "positions": positions,
                    "times": times,
                    "metadata": data,
                }
                status["submissions"] += 1
        elif event == "expo_trajectory_sample":
            action = _as_array(data.get("reference_action"), (7,))
            metadata = data.get("metadata", {})
            if action is not None:
                samples.append((recorded_t, action, metadata))
                status["samples"] += 1

    if not observations:
        raise RuntimeError("no completed expo_observation records found")
    observations.sort(key=lambda x: x[0])
    measured_t = np.array([x[0] for x in observations])
    measured = np.array([x[2] for x in observations])
    episode = _episode_ids(measured_t)

    # A model chunk is represented by its first predicted target and its
    # delta from the source joint state. The full chunk is retained in the
    # NPZ sidecar for future diagnostics.
    model_t, model_abs, model_delta, model_duration = [], [], [], []
    for item in inferences.values():
        source_t = item["source_t"]
        source = np.array(
            [row[2] for row in observations if abs(row[0] - source_t) < 0.02]
        )
        if len(source) == 0:
            source = measured[np.argmin(abs(measured_t - source_t))]
        else:
            source = source[0]
        model_t.append(source_t + PERIOD)
        model_abs.append(item["actions"][0])
        model_delta.append(item["actions"][0] - source)
        model_duration.append(item["duration_s"])
    model_t = np.asarray(model_t)
    model_abs = np.asarray(model_abs)
    model_delta = np.asarray(model_delta)
    model_duration = np.asarray(model_duration)

    sample_t = np.array([x[0] for x in samples])
    sample_y = np.array([x[1] for x in samples])
    sample_order = np.argsort(sample_t)
    sample_t, sample_y = sample_t[sample_order], sample_y[sample_order]
    sample_episode = _episode_ids(sample_t)
    model_episode = _episode_ids(model_t) if len(model_t) else np.array([], dtype=int)

    ros = np.full_like(measured, np.nan)
    model_abs_grid = np.full_like(measured, np.nan)
    model_delta_grid = np.full_like(measured, np.nan)
    for ep in np.unique(episode):
        target = measured_t[episode == ep]
        if len(target) == 0:
            continue
        mask = sample_episode == ep
        ros[episode == ep] = _interp_episode(sample_t[mask], sample_y[mask], target)
        if len(model_t):
            mask = model_episode == ep
            model_abs_grid[episode == ep] = _interp_episode(
                model_t[mask], model_abs[mask], target
            )
            model_delta_grid[episode == ep] = _interp_episode(
                model_t[mask], model_delta[mask], target
            )

    return {
        "measured_t": measured_t,
        "episode": episode,
        "measured": measured,
        "raw_delta": model_delta_grid,
        "absolute_target": model_abs_grid,
        "ros_reference": ros,
        "model_chunks_t": model_t,
        "model_chunks": model_abs,
        "model_chunks_delta": model_delta,
        "model_duration": model_duration,
        "status": status,
    }


def save_outputs(data, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    t = data["measured_t"] - data["measured_t"][0]
    episode = data["episode"]
    names = ["measured", "raw_delta", "absolute_target", "ros_reference"]
    labels = {
        "measured": "measured joint state q",
        "raw_delta": "model delta (reconstructed)",
        "absolute_target": "converted absolute model target",
        "ros_reference": "submitted ROS reference",
    }
    np.savez_compressed(
        output_dir / "rtc_jitter_curves.npz",
        time_s=t,
        episode=episode,
        measured=data["measured"],
        raw_delta=data["raw_delta"],
        absolute_target=data["absolute_target"],
        ros_reference=data["ros_reference"],
        model_chunks_t=data["model_chunks_t"] - data["measured_t"][0],
        model_chunks=data["model_chunks"],
        model_chunks_delta=data["model_chunks_delta"],
    )
    with (output_dir / "rtc_jitter_curves.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["time_s", "episode"]
            + [f"{name}_{joint}" for name in names for joint in JOINTS]
        )
        for i in range(len(t)):
            row = [t[i], int(episode[i])]
            for name in names:
                row.extend(data[name][i].tolist())
            writer.writerow(row)

    colors = plt.get_cmap("tab10")(np.arange(7))
    fig, axes = plt.subplots(4, 1, figsize=(16, 13), sharex=True)
    for ax, name in zip(axes, names, strict=True):
        values = data[name]
        for joint, color in enumerate(colors):
            ax.plot(t, values[:, joint], color=color, linewidth=0.7, label=JOINTS[joint])
        for boundary in np.where(np.diff(episode) > 0)[0]:
            ax.axvline(t[boundary], color="black", alpha=0.25, linewidth=0.7)
        ax.set_ylabel("rad")
        ax.set_title(labels[name])
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("elapsed time in recorded run (s)")
    axes[0].legend(ncol=7, fontsize=8, loc="upper right")
    fig.suptitle("RTC four-layer joint curves; vertical lines mark episode boundaries")
    fig.tight_layout()
    fig.savefig(output_dir / "rtc_jitter_curves_4panel.png", dpi=160)
    plt.close(fig)

    # A compact curve for quickly comparing command variation across layers.
    fig, ax = plt.subplots(figsize=(16, 5))
    for name in names:
        values = data[name]
        if name == "raw_delta":
            magnitude = np.sqrt(np.nanmean(values**2, axis=1))
        else:
            magnitude = np.sqrt(np.nanmean(values**2, axis=1))
        ax.plot(t, magnitude, linewidth=1.0, label=labels[name])
    ax.set_xlabel("elapsed time in recorded run (s)")
    ax.set_ylabel("joint-vector RMS (rad)")
    ax.set_title("Aggregate magnitude of the four recorded layers")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "rtc_jitter_curves_rms.png", dpi=160)
    plt.close(fig)

    summary = {
        **data["status"],
        "episodes": int(episode.max() + 1),
        "duration_s": float(t[-1]),
        "model_inference_duration_s": {
            "median": float(np.nanmedian(data["model_duration"]))
            if len(data["model_duration"])
            else None,
            "p95": float(np.nanpercentile(data["model_duration"], 95))
            if len(data["model_duration"])
            else None,
        },
        "note": (
            "raw_delta is reconstructed as converted absolute model target minus the "
            "source measured state. The saved RRD does not expose the pre-conversion "
            "normalized tensor separately. ros_reference is the scheduled end-of-period "
            "reference recorded by expo_trajectory_sample."
        ),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rrd", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = extract(args.rrd)
    summary = save_outputs(data, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

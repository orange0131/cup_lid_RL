"""Rebuild disposable run summaries and event indexes from recorded evidence."""

from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from ._live import atomic_json, read_json, process_identity, is_alive
from .record import read_metadata, read_records


def json_value(value):
    if isinstance(value, np.ndarray):
        if value.size <= 256 and value.ndim <= 2:
            return json_value(value.tolist())
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, bytes):
        return {"type": "bytes", "length": len(value)}
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(path):
    try:
        value = read_json(path)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


@contextmanager
def _lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("a review is already being generated") from None
        yield


class _Stats:
    def __init__(self):
        self.count, self.total, self.minimum, self.maximum = 0, 0.0, None, None

    def add(self, value):
        if isinstance(value, (int, float)) and math.isfinite(value):
            self.count += 1
            self.total += value
            self.minimum = value if self.minimum is None else min(self.minimum, value)
            self.maximum = value if self.maximum is None else max(self.maximum, value)

    def result(self):
        return {
            "count": self.count,
            "min": self.minimum,
            "max": self.maximum,
            "mean": self.total / self.count if self.count else None,
        }


def observation_clock(observation):
    extra = observation.get("extra") or {}
    return extra.get("clock_id") or extra.get("clock") or "unspecified"


def image_stamp(observation, name):
    sensor = (observation.get("extra") or {}).get("sensors", {}).get(name, {})
    stamp = sensor.get("stamp_ns")
    if stamp is None:
        seconds = (observation.get("image_times") or {}).get(name)
        stamp = round(seconds * 1e9) if seconds is not None else None
    return stamp, sensor.get("clock_id") or observation_clock(observation)


def event_value(record):
    data = dict(record.data)
    observation = data.get("observation")
    if isinstance(observation, dict):
        data["observation"] = {
            **observation,
            "images": {
                name: {"shape": list(image.shape), "dtype": str(image.dtype)}
                for name, image in observation.get("images", {}).items()
                if isinstance(image, np.ndarray)
            },
        }
    return {
        "sequence": record.sequence,
        "step": record.step,
        "recorded_at_ns": record.recorded_at_ns,
        "timestamp_ns": record.timestamp_ns,
        "clock_id": record.clock_id,
        "data": json_value(data),
    }


def build_review(directory, *, partial=False, videos=False):
    directory = Path(directory).expanduser().resolve()
    output = directory / "review"
    with _lock(output):
        atomic_json(
            output / "status.json",
            {
                "state": "running",
                "process": process_identity(),
                "started_at_ns": time.time_ns(),
            },
        )
        temporary = output / "events.jsonl.tmp"
        try:
            previous = _json(output / "summary.json")
            summary = _summarize(directory, temporary, partial=partial)
            os.replace(temporary, output / "events.jsonl")
            summary["artifacts"] = [{"path": "events.jsonl", "kind": "events"}]
            source = directory / "records.rrd"
            if not source.exists():
                source = directory / "records.rrd.partial"
            stat = source.stat()
            summary["source"] = {
                "name": source.name,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
            if previous.get("source") == summary["source"]:
                summary["artifacts"].extend(
                    a
                    for a in previous.get("artifacts", [])
                    if a["kind"] != "events" and (output / a["path"]).is_file()
                )
            atomic_json(output / "summary.json", summary)
            if videos:
                from .video import export_videos

                generated = export_videos(directory, output / "videos")
                summary["artifacts"] = [
                    a for a in summary["artifacts"] if a["kind"] != "video"
                ] + generated
                atomic_json(output / "summary.json", summary)
            atomic_json(output / "summary.json", summary)
            atomic_json(
                output / "status.json",
                {"state": "complete", "finished_at_ns": time.time_ns()},
            )
            return summary
        except Exception as error:
            atomic_json(
                output / "status.json",
                {
                    "state": "failed",
                    "error": str(error),
                    "finished_at_ns": time.time_ns(),
                },
            )
            raise
        finally:
            temporary.unlink(missing_ok=True)


def _summarize(directory, events_path, *, partial):
    path = directory / "records.rrd"
    manifest, execution = (
        _json(directory / "run.json"),
        _json(directory / "execution.json"),
    )
    if (
        execution
        and execution.get("phase") not in ("finished", "failed", "cancelled", "lost")
        and not is_alive(execution.get("process"))
    ):
        execution = {**execution, "phase": "lost"}
    if manifest.get("state") == "running" and not is_alive(manifest.get("process")):
        manifest = {**manifest, "state": "unknown"}
    storage = {"state": "complete"}
    description = {}
    if partial:
        from .record.rrd import read_diagnostic_records

        if not path.exists():
            path = directory / "records.rrd.partial"
        records = read_diagnostic_records(path, storage)
    else:
        description = read_metadata(path)
        manifest = {
            **manifest,
            **description["metadata"].get("run", {}),
            **description["completion"],
        }
        records = read_records(path)
    outcomes = {
        "execution": execution.get("phase", manifest.get("state", "unknown")),
        "sequence_complete": None,
        "physical_success": None,
        "stop_confirmed": None,
        "cleanup_complete": execution.get("cleanup_complete"),
        "storage": None,
    }
    counts, timings, stages, opened, errors, cameras = Counter(), {}, [], {}, [], {}
    event_counts = Counter()
    operation_counts = Counter()
    per_step = {"action", "approval", "controller"}
    series_fields = set()
    residuals = []
    observation_clocks = set()
    first, last, previous_time, previous_state = None, None, None, {}
    provenance = {
        "config": manifest.get("config"),
        "metadata": manifest.get("metadata"),
        **description.get("metadata", {}).get("provenance", {}),
    }
    with events_path.open("w") as events:
        for record in records:
            data = record.data
            event = str(data.get("event", "record"))
            counts["records"] += 1
            event_counts[event] += 1
            counts["steps"] += event == "step"
            first = record.recorded_at_ns if first is None else first
            last = record.recorded_at_ns
            events.write(
                json.dumps(event_value(record), ensure_ascii=False, allow_nan=False)
                + "\n"
            )
            if event == "stop":
                outcomes["stop_confirmed"] = data.get("confirmed")
            for key in ("sequence_complete", "physical_success"):
                if key in data:
                    outcomes[key] = data[key]
            if event == "experiment_setup":
                provenance["setup"] = json_value(data)
            if event == "provenance":
                provenance.update(json_value(data))
            stage = data.get("stage")
            operation = data.get("operation_id") or stage
            if event.endswith("_started") and operation is not None:
                item = {
                    "stage": stage,
                    "operation_id": data.get("operation_id"),
                    "event": event,
                    "start_sequence": record.sequence,
                    "end_sequence": None,
                    "started_at_ns": last,
                    "duration_seconds": None,
                    "status": "unfinished",
                }
                kind = event.removesuffix("_started")
                if kind not in per_step:
                    stages.append(item)
                opened[(kind, operation)] = item
            elif event.endswith(("_completed", "_failed")) and operation is not None:
                kind = event.rsplit("_", 1)[0]
                operation_counts[event] += 1
                timings.setdefault(kind + "_operation_seconds", _Stats()).add(
                    data.get("duration_seconds")
                )
                item = opened.pop((kind, operation), None)
                if item is not None:
                    item.update(
                        end_sequence=record.sequence,
                        duration_seconds=data.get(
                            "duration_seconds", (last - item["started_at_ns"]) / 1e9
                        ),
                        status=event.rsplit("_", 1)[1],
                    )
                    if kind in per_step and event.endswith("_failed"):
                        stages.append(item)
                else:
                    stages.append(
                        {
                            "stage": stage,
                            "operation_id": data.get("operation_id"),
                            "event": event,
                            "start_sequence": None,
                            "end_sequence": record.sequence,
                            "started_at_ns": None,
                            "duration_seconds": data.get("duration_seconds"),
                            "status": event.rsplit("_", 1)[1],
                        }
                    )
            if data.get("error") is not None or event.endswith(("_error", "_failed")):
                if len(errors) < 100:
                    errors.append(
                        {
                            "sequence": record.sequence,
                            "event": event,
                            "stage": stage,
                            "error": json_value(data.get("error")),
                        }
                    )
                counts["errors"] += 1
            for key, value in data.items():
                if key.endswith("_seconds"):
                    timings.setdefault(key, _Stats()).add(value)
            if event == "step":
                commanded = data.get("action")
                measured = (
                    (data.get("observation") or {}).get("state", {}).get("joint_pos")
                )
                if (
                    isinstance(commanded, np.ndarray)
                    and isinstance(measured, np.ndarray)
                    and commanded.shape == measured.shape
                    and commanded.ndim == 1
                ):
                    if not residuals:
                        residuals = [_Stats() for _ in commanded]
                    for statistic, residual in zip(
                        residuals, np.abs(commanded - measured)
                    ):
                        statistic.add(float(residual))
                if not series_fields:

                    def fields(value, prefix):
                        if isinstance(value, dict):
                            for key, child in value.items():
                                yield from fields(child, prefix + "/" + str(key))
                        elif (
                            isinstance(value, (list, tuple, np.ndarray))
                            and np.ndim(value) == 1
                        ):
                            for i, child in enumerate(value):
                                yield from fields(child, prefix + "/" + str(i))
                        elif isinstance(value, (int, float, np.number)):
                            yield prefix

                    series_fields.update(fields(data.get("action"), "action"))
                    series_fields.update(
                        fields(
                            (data.get("observation") or {}).get("state", {}),
                            "observation/state",
                        )
                    )
                    series_fields.update(
                        key
                        for key, value in data.items()
                        if isinstance(value, (int, float))
                    )
                if previous_time is not None:
                    timings.setdefault("record_interval_seconds", _Stats()).add(
                        (last - previous_time) / 1e9
                    )
                previous_time = last
            observation = data.get("observation") or {}
            clock = observation_clock(observation)
            state_time = observation.get("state_time")
            if observation.get("images"):
                counts["image_observations"] += 1
                counts["missing_state_times"] += state_time is None
                observation_clocks.add(clock)
            if state_time is not None:
                if clock in previous_state:
                    delta = state_time - previous_state[clock]
                    counts["repeated_states"] += delta == 0
                    counts["state_clock_regressions"] += delta < 0
                    timings.setdefault(f"state_interval_seconds:{clock}", _Stats()).add(
                        delta
                    )
                previous_state[clock] = state_time
            for name, image in observation.get("images", {}).items():
                timestamp, image_clock = image_stamp(observation, name)
                camera = cameras.setdefault(
                    name,
                    {
                        "samples": 0,
                        "repeated_timestamps": 0,
                        "clock_regressions": 0,
                        "missing_timestamps": 0,
                        "clocks": [],
                        "shape": list(image.shape),
                        "first_timestamp_ns": None,
                        "last_timestamp_ns": None,
                    },
                )
                camera["samples"] += 1
                if image_clock not in camera["clocks"]:
                    camera["clocks"].append(image_clock)
                if (
                    state_time is not None
                    and timestamp is not None
                    and image_clock == clock
                ):
                    timings.setdefault(f"image_age_seconds:{name}", _Stats()).add(
                        state_time - timestamp / 1e9
                    )
                if timestamp is None:
                    camera["missing_timestamps"] += 1
                elif camera["last_timestamp_ns"] is not None:
                    camera["repeated_timestamps"] += (
                        timestamp == camera["last_timestamp_ns"]
                    )
                    camera["clock_regressions"] += (
                        timestamp < camera["last_timestamp_ns"]
                    )
                if camera["first_timestamp_ns"] is None:
                    camera["first_timestamp_ns"] = timestamp
                camera["last_timestamp_ns"] = timestamp
    outcomes["storage"] = storage["state"]
    stages.extend(item for (kind, _), item in opened.items() if kind in per_step)
    if execution.get("error"):
        errors.append(
            {"event": "execution", "error": execution["error"], "sequence": None}
        )
    return {
        "schema_version": 1,
        "state": "complete",
        "generated_at_ns": time.time_ns(),
        "run": manifest.get("id"),
        "name": manifest.get("name", directory.name),
        "outcomes": outcomes,
        "storage": storage,
        "counts": dict(counts),
        "event_counts": dict(event_counts),
        "duration_seconds": None if first is None else (last - first) / 1e9,
        "first_recorded_at_ns": first,
        "last_recorded_at_ns": last,
        "stages": stages,
        "errors": errors,
        "cameras": cameras,
        "provenance": provenance,
        "series_fields": sorted(series_fields),
        "command_feedback_abs_error": [value.result() for value in residuals],
        "observation_clocks": sorted(observation_clocks),
        "operation_counts": dict(operation_counts),
        "timings": {key: value.result() for key, value in timings.items()},
    }


def read_events(directory, *, offset=0, limit=50, event=None, stage=None):
    if (
        type(offset) is not int
        or offset < 0
        or type(limit) is not int
        or not 1 <= limit <= 100
    ):
        raise ValueError("offset must be nonnegative and limit between 1 and 100")
    items, matched = [], 0
    with (Path(directory) / "review" / "events.jsonl").open() as source:
        for line in source:
            item = json.loads(line)
            if event is not None and item["data"].get("event") != event:
                continue
            if (
                stage is not None
                and item["data"].get(
                    "stage", item["data"].get("action_meta", {}).get("stage")
                )
                != stage
            ):
                continue
            matched += 1
            if matched > offset:
                items.append(item)
            if len(items) > limit:
                break
    return {"items": items[:limit], "offset": offset, "has_more": len(items) > limit}


def review_options(value):
    if value is False or value is None:
        return None
    if value is True:
        return {}
    if (
        not isinstance(value, dict)
        or set(value) - {"videos"}
        or any(type(v) is not bool for v in value.values())
    ):
        raise ValueError("review must be a boolean or videos boolean options")
    return dict(value)


def start_review(directory, *, videos=False, partial=False):
    import subprocess
    import sys
    import threading
    from ._live import is_alive

    output = Path(directory).resolve() / "review"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".launch.lock").open("a") as launch:
        fcntl.flock(launch, fcntl.LOCK_EX)
        status = _json(output / "status.json")
        if status.get("state") in ("pending", "running") and is_alive(
            status.get("process")
        ):
            return status
        command = [
            sys.executable,
            "-m",
            "lia_workbench.review",
            str(Path(directory).resolve()),
        ]
        command.extend(
            flag
            for flag, enabled in [("--videos", videos), ("--partial", partial)]
            if enabled
        )
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        status = {
            "state": "pending",
            "process": process_identity(process.pid),
            "started_at_ns": time.time_ns(),
        }
        atomic_json(output / "status.json", status)
    threading.Thread(target=process.wait, daemon=True, name="review-reaper").start()
    return status


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--videos", action="store_true")
    parser.add_argument("--partial", action="store_true")
    options = parser.parse_args()
    os.nice(10)
    with (options.directory / "review" / ".launch.lock").open("a") as launch:
        fcntl.flock(launch, fcntl.LOCK_EX)
    build_review(options.directory, partial=options.partial, videos=options.videos)

"""Offline VFR videos with an explicit record-to-playback timeline."""

from fractions import Fraction
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

import av
import numpy as np
from PIL import Image, ImageDraw

from .record import read_records
from .review import image_stamp, observation_clock


class _Video:
    def __init__(self, path, image, clock):
        self.path, self.clock = path, clock
        self.temporary = path.with_suffix(".tmp.mp4")
        self.container = av.open(
            str(self.temporary), "w", options={"movflags": "+faststart"}
        )
        self.stream = self.container.add_stream("libx264", rate=30)
        width, height = image.size
        self.stream.width, self.stream.height = width // 2 * 2, height // 2 * 2
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = self.stream.codec_context.time_base = Fraction(
            1, 1_000_000
        )
        self.stream.options = {"preset": "veryfast", "crf": "23", "bf": "0"}
        self.stream.codec_context.thread_count = 2
        self.origin, self.last, self.frames, self.pending = None, None, 0, None
        self.timeline_path = path.with_suffix(".jsonl")
        self.timeline = self.timeline_path.with_suffix(".tmp").open("w")

    def add(self, image, timestamp, record, *, source_timestamp=None):
        if self.origin is None:
            self.origin = timestamp
        pts = round((timestamp - self.origin) / 1000)
        if self.last is not None and pts < self.last:
            raise ValueError(f"{self.path.name}: video clock moved backwards")
        self.timeline.write(
            json.dumps(
                {
                    "sequence": record.sequence,
                    "step": record.step,
                    "recorded_at_ns": record.recorded_at_ns,
                    "source_timestamp_ns": source_timestamp,
                    "clock_id": self.clock,
                    "seconds": pts / 1e6,
                }
            )
            + "\n"
        )
        if pts == self.last:
            return
        if self.pending is not None:
            self.pending.duration = pts - self.last
            for packet in self.stream.encode(self.pending):
                self.container.mux(packet)
        frame = av.VideoFrame.from_image(image).reformat(
            width=self.stream.width, height=self.stream.height
        )
        frame.pts, frame.time_base = pts, Fraction(1, 1_000_000)
        self.pending, self.last = frame, pts
        self.frames += 1

    def close(self):
        if self.pending is not None:
            self.pending.duration = 33333
            for packet in self.stream.encode(self.pending):
                self.container.mux(packet)
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        self.timeline.close()
        os.replace(self.temporary, self.path)
        os.replace(self.timeline_path.with_suffix(".tmp"), self.timeline_path)
        return {
            "path": "videos/" + self.path.name,
            "kind": "video",
            "clock_id": self.clock,
            "timeline": "videos/" + self.timeline_path.name,
            "frames": self.frames,
            "origin_timestamp_ns": self.origin,
            "duration_seconds": (self.last or 0) / 1e6 + 1 / 30,
            "last_frame_hold_seconds": 1 / 30,
        }

    def abort(self):
        self.container.close()
        self.timeline.close()
        self.temporary.unlink(missing_ok=True)
        self.timeline_path.with_suffix(".tmp").unlink(missing_ok=True)


def rgb_image(array):
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("video export requires uint8 RGB/RGBA images")
    image = Image.fromarray(array).convert("RGB")
    image.thumbnail((640, 640))
    return image


def export_videos(directory, output):
    directory, output = Path(directory), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((directory / "review" / "summary.json").read_text())
    cameras = summary["cameras"]
    source_clock = {
        name: (
            not value["missing_timestamps"]
            and not value["clock_regressions"]
            and len(value["clocks"]) == 1
        )
        for name, value in cameras.items()
    }
    encoders, artifacts = {}, []
    filenames, used = {}, {"mosaic"}
    for name in cameras:
        candidate = quote(name, safe="")
        while candidate in used:
            candidate += "-camera"
        filenames[name] = candidate
        used.add(candidate)
    mosaic = None
    common_clocks = {
        value["clocks"][0] for value in cameras.values() if len(value["clocks"]) == 1
    }
    mosaic_source = (
        bool(cameras)
        and all(source_clock.values())
        and len(common_clocks) == 1
        and set(summary.get("observation_clocks", [])) == common_clocks
        and not summary["counts"].get("missing_state_times", 0)
        and not summary["counts"].get("state_clock_regressions", 0)
    )
    try:
        for record in read_records(directory / "records.rrd"):
            observation = record.data.get("observation") or {}
            images = observation.get("images", {})
            if not images:
                continue
            tiles = []
            for name in cameras:
                if name not in images:
                    tiles.append((name, None, None))
                    continue
                image = rgb_image(images[name])
                timestamp, clock = image_stamp(observation, name)
                if not source_clock[name]:
                    clock = "unix_recorded"
                stamp = timestamp if source_clock[name] else record.recorded_at_ns
                if name not in encoders:
                    encoders[name] = _Video(
                        output / (filenames[name] + ".mp4"), image, clock
                    )
                encoders[name].add(image, stamp, record, source_timestamp=timestamp)
                tiles.append((name, image, timestamp))
            canvas = Image.new("RGB", (640, 224 * math.ceil(len(tiles) / 2)))
            draw = ImageDraw.Draw(canvas)
            for i, (name, image, timestamp) in enumerate(tiles):
                x, y = (i % 2) * 320, (i // 2) * 224
                if image is not None:
                    tile = image.copy()
                    tile.thumbnail((320, 200))
                    canvas.paste(tile, (x, y + 24))
                draw.text((x + 4, y + 5), f"{name}  source={timestamp}", fill="white")
            state_time = observation.get("state_time")
            if (
                mosaic_source
                and state_time is not None
                and observation_clock(observation) in common_clocks
            ):
                timestamp, clock = (
                    round(state_time * 1e9),
                    observation_clock(observation),
                )
            else:
                timestamp, clock = record.recorded_at_ns, "unix_recorded"
            if mosaic is None:
                mosaic = _Video(output / "mosaic.mp4", canvas, clock)
            if mosaic.clock != clock:
                raise ValueError(
                    "observation clock differs from review summary; rebuild the summary"
                )
            mosaic.add(
                canvas,
                timestamp,
                record,
                source_timestamp=timestamp if mosaic_source else None,
            )
        for name, encoder in encoders.items():
            artifacts.append(
                {
                    **encoder.close(),
                    "camera": name,
                    "timing": "source" if source_clock[name] else "recorded_fallback",
                }
            )
        if mosaic is not None:
            artifacts.append(
                {
                    **mosaic.close(),
                    "camera": "mosaic",
                    "timing": "observation snapshots; cameras not synchronized",
                }
            )
        return artifacts
    except BaseException:
        for encoder in [*encoders.values(), *([mosaic] if mosaic is not None else [])]:
            encoder.abort()
        raise

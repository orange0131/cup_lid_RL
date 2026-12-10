import json

import av
import numpy as np
import pytest

import lia_workbench as wb
from lia_workbench.review import build_review


def test_video_preserves_irregular_source_time_and_record_links(tmp_path):
    run = wb.init(dir=tmp_path, review=False)
    for seconds in [5.0, 5.1, 7.0, 7.0]:
        wb.log(
            {
                "event": "step",
                "observation": {
                    "images": {"cam0": np.full((32, 48, 3), 100, np.uint8)},
                    "image_times": {"cam0": seconds},
                    "state_time": seconds,
                    "extra": {
                        "clock_id": "sim",
                        "sensors": {"cam0": {"sample_id": str(seconds)}},
                    },
                },
            }
        )
    wb.finish()
    summary = build_review(run.dir, videos=True)
    assert summary["cameras"]["cam0"]["samples"] == 4
    assert summary["cameras"]["cam0"]["repeated_timestamps"] == 1
    video = next(item for item in summary["artifacts"] if item.get("camera") == "cam0")
    with av.open(str(run.dir / "review" / video["path"])) as container:
        frames = list(container.decode(video=0))
    assert [float(frame.pts * frame.time_base) for frame in frames] == pytest.approx(
        [0.0, 0.1, 2.0], abs=0.002
    )
    assert video["clock_id"] == "sim"
    assert video["duration_seconds"] >= 2.0
    timeline = [
        json.loads(line)
        for line in (run.dir / "review" / video["timeline"]).read_text().splitlines()
    ]
    assert [entry["sequence"] for entry in timeline] == [0, 1, 2, 3]
    assert [entry["seconds"] for entry in timeline] == [0.0, 0.1, 2.0, 2.0]
    assert any(item.get("camera") == "mosaic" for item in summary["artifacts"])


def test_missing_state_time_uses_one_mosaic_clock_for_entire_export(tmp_path):
    run = wb.init(dir=tmp_path, review=False)
    for state_time in [None, 2.0]:
        wb.log(
            {
                "observation": {
                    "images": {"cam0": np.zeros((16, 16, 3), np.uint8)},
                    "image_times": {"cam0": 1.0 if state_time is None else 2.0},
                    "state_time": state_time,
                    "extra": {"clock_id": "sim"},
                }
            }
        )
    wb.finish()
    summary = build_review(run.dir, videos=True)
    mosaic = next(a for a in summary["artifacts"] if a.get("camera") == "mosaic")
    assert mosaic["clock_id"] == "unix_recorded"


def test_camera_names_do_not_collide_with_mosaic(tmp_path):
    run = wb.init(dir=tmp_path, review=False)
    wb.log(
        {
            "observation": {
                "images": {
                    name: np.zeros((16, 16, 3), np.uint8)
                    for name in ["mosaic", "camera-mosaic", "mosaic-camera"]
                }
            }
        }
    )
    wb.finish()
    summary = build_review(run.dir, videos=True)
    videos = [a for a in summary["artifacts"] if a["kind"] == "video"]
    assert len({a["path"] for a in videos}) == 4


def test_summary_rebuild_keeps_existing_media_for_same_recording(tmp_path):
    run = wb.init(dir=tmp_path, review=False)
    wb.log({"observation": {"images": {"cam0": np.zeros((16, 16, 3), np.uint8)}}})
    wb.finish()
    original = build_review(run.dir, videos=True)
    rebuilt = build_review(run.dir)
    assert rebuilt["artifacts"] == original["artifacts"]

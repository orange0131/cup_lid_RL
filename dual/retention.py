"""Remove only the closed SQLite recording of a newly discarded local episode."""

import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .setup import IDENTITY, LOCAL


def _check_video(video, frames):
    if not video.is_file() or video.is_symlink():
        raise ValueError(f"缺少视频或路径异常 {video.name}")
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_frames,nb_read_packets",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    if result.stderr or result.stdout.strip() != f"{frames},{frames}":
        raise ValueError(f"视频帧数或数据异常 {video.name}")


def _remove_if_ready(path, choice):
    # The exporter writes COMPLETE before its process exits. Only the controller
    # confirms a successful exit. Either the reviewer or the exporter may finish last.
    report = path / "video_export.json"
    if not report.exists():
        return "等待视频导出"
    export = json.loads(report.read_text())
    if export.get("status") == "FAILED":
        return "视频导出失败，保留原始录制"
    if export.get("status") != "COMPLETE" or export.get("export_confirmed") is not True:
        return "等待视频导出完成并确认"
    frames = export.get("frames")
    if type(frames) is not int or frames <= 0:
        raise ValueError("导出帧数异常")
    bag = path / "rosbag/rosbag_0.db3"
    if not bag.exists():
        return None
    if (path / "rosbag").is_symlink() or (path / "video").is_symlink():
        raise ValueError("录制或视频目录为符号链接")
    if bag.is_symlink() or not bag.is_file() or list(bag.parent.glob("*.db3")) != [bag]:
        raise ValueError("录制文件路径或分卷异常")
    original = bag.stat()
    if json.loads((path / "recording.json").read_text()).get("status") != "COMPLETE":
        raise ValueError("录制未完成")
    (trace,) = (path / "logs").glob("rtc-*")
    key = hashlib.sha256((IDENTITY + trace.name).encode()).hexdigest()
    accepted = LOCAL / "accepted_lid" / f"{key}.npz"
    for view in ("head", "left_wrist", "right_wrist", "three_cameras"):
        _check_video(path / "video" / f"{view}.mp4", frames)
    if (
        accepted.exists()
        or bag.lstat() != original
        or json.loads((path / "review_choice.json").read_text()) != choice
        or json.loads(report.read_text()) != export
    ):
        raise ValueError("回合已入库或校验期间文件状态发生变化")
    bag.unlink()
    return (
        f"原始录制已删除，释放 {original.st_blocks / 2**21:.2f} GiB，视频和日志已保留"
    )


def cleanup_discarded(directory):
    """Best effort. Never turn a cleanup error into a failed export or review."""
    path = Path(directory).absolute()
    decision = path / "review_choice.json"
    try:
        if (
            path.parent.parent != LOCAL / "episodes"
            or path.resolve() != path
            or not decision.is_file()
            or decision.is_symlink()
        ):
            return
        # The review file is published once via hard link, never rewritten.
        with decision.open() as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            choice = json.load(stream)
            if (
                choice.get("decision") != "discard"
                or choice.get("cleanup_raw") is not True
            ):
                return
            try:
                message = _remove_if_ready(path, choice)
            except (
                OSError,
                ValueError,
                TypeError,
                AttributeError,
                subprocess.SubprocessError,
            ) as exc:
                message = f"原始录制未删除，{exc}"
            if message:
                print(f"{path.name} · {message}", flush=True)
                log = path / "raw_cleanup.log"
                if not log.is_symlink():
                    with log.open("a") as out:
                        print(message, file=out)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"无法处理录制清理记录 {path} {exc}", file=sys.stderr)

"""Head RGB startup checks for the dual tea station, independent of ROS imports."""

from collections import deque
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import yaml

from .setup import LOCAL

PROFILE_ENV = "SHARPA_CAMERA_CAM0_PARAMS"


def prepare_profile():
    """Use a private camera overlay, never modify the shared station's profile."""
    source = Path(os.environ[PROFILE_ENV])
    settings = yaml.safe_load(source.read_text())
    if not (
        settings["time_domain"] == "global"
        and settings["enable_color"] is True
        and (settings["color_width"], settings["color_height"], settings["color_fps"])
        == (640, 400, 20)
        and settings["enable_laser"] is False
        and settings["enable_ldp"] is False
    ):
        raise ValueError("主相机配置与工位不符，拒绝覆盖")
    # With RGB alone the 435Le can announce 20 Hz but return near-black 30 Hz.
    # Keep the second 20 Hz stream open, without frame sync or manual AE overrides.
    settings.update(
        enable_depth=True,
        depth_width=640,
        depth_height=400,
        depth_fps=20,
        depth_format="Y16",
        enable_frame_sync=False,
        enable_color_auto_exposure=True,
        color_exposure=-1,
        color_gain=-1,
    )
    target = LOCAL / "cam0-dual.yaml"
    text = yaml.safe_dump(settings, sort_keys=False)
    if not target.is_file() or target.read_text() != text:
        with tempfile.NamedTemporaryFile("w", dir=LOCAL, delete=False) as f:
            f.write(text)
        os.replace(f.name, target)
    os.environ[PROFILE_ENV] = str(target)
    return target


class HeadStartup:
    """Check a rolling 3 s of actually received, time-stamped cam0 RGB data."""

    def __init__(self):
        self.window = deque(maxlen=256)
        self.start = None
        self.report = None
        self.detail = "等待主相机三秒连续有效画面"

    def observe(self, message, stamp_ns, received_ns):
        if (message.width, message.height) != (640, 400):
            raise ValueError(f"主相机分辨率异常 {message.width}×{message.height}")
        if self.start is None:
            self.start = received_ns
        if self.window:
            src, rx = self.window[-1][:2]
            if not (
                0 < stamp_ns - src <= 150_000_000
                and 0 < received_ns - rx <= 150_000_000
            ):
                self.window.clear()
        pixels = np.frombuffer(message.data, dtype=np.uint8).reshape(
            message.height, message.step
        )
        rgb = pixels[::8, : message.width * 3].reshape(-1, message.width, 3)[:, ::8, :]
        if message.encoding == "bgr8":
            rgb = rgb[:, :, ::-1]
        elif message.encoding != "rgb8":
            raise ValueError("主相机格式异常")
        y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        self.window.append(
            (stamp_ns, received_ns, float(y.mean()), float((y < 25).mean()))
        )
        while len(self.window) > 1 and received_ns - self.window[1][1] >= 3_000_000_000:
            self.window.popleft()
        self.report = None
        if received_ns - self.window[0][1] >= 3_000_000_000:
            stamps, arrivals, levels, dark = np.asarray(self.window).T
            count = len(levels)
            hz = (count - 1) * 1e9 / (stamps[-1] - stamps[0])
            rx_hz = (count - 1) * 1e9 / (arrivals[-1] - arrivals[0])
            # A 30 Hz stream with every third message lost can average 20 Hz.
            periods = np.diff(stamps) / 1e6
            regular = np.mean((periods >= 40) & (periods <= 60))
            stats = dict(
                frames=count,
                source_hz=round(float(hz), 2),
                arrival_hz=round(float(rx_hz), 2),
                regular_intervals_pct=round(float(regular * 100), 1),
                luma=round(float(levels.mean()), 1),
                min_luma=round(float(levels.min()), 1),
                max_luma=round(float(levels.max()), 1),
                max_dark_pct=round(float(dark.max() * 100), 1),
            )
            if (
                all(18 <= rate <= 22 for rate in (hz, rx_hz))
                and regular >= 0.85
                and levels.min() >= 45
                and levels.max() <= 220
                and dark.max() <= 0.65
            ):
                self.report = stats
            else:
                self.detail = (
                    "主相机实测帧率或亮度异常（要求 18–22 Hz、亮度 45–220、暗像素≤65%） "
                    + json.dumps(stats)
                )
        if self.report is None and received_ns - self.start >= 12_000_000_000:
            raise RuntimeError(self.detail + "，未通过启动验收")

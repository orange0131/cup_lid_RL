"""Synthetic multimodal experiment; no robot, ROS or Inspect dependency."""

from contextlib import contextmanager
import math
import time

import numpy as np


@contextmanager
def experiment(config):
    steps, interval = int(config.get("steps", 200)), float(config.get("interval", 0.05))
    if not 1 <= steps <= 100000 or not 0.001 <= interval <= 10:
        raise ValueError("steps must be 1..100000 and interval .001..10 seconds")
    y, x = np.mgrid[:96, :128]

    def records():
        for step in range(steps):
            time.sleep(interval)
            phase = step * 0.08
            rgb = np.stack(
                ((x * 2 + step) % 256, (y * 2) % 256, np.full_like(x, 120)), axis=-1
            ).astype(np.uint8)
            depth = (1000 + 500 * np.sin(x / 20 + phase) * np.cos(y / 20)).astype(
                np.uint16
            )[..., None]
            tactile = np.clip(
                255
                * np.exp(-((x - 64 - 20 * math.sin(phase)) ** 2 + (y - 48) ** 2) / 180),
                0,
                255,
            ).astype(np.uint8)[..., None]
            yield {
                "event": "step",
                "progress": (step + 1) / steps,
                "signal": math.sin(phase),
                "images": {"camera": rgb, "tactile": tactile},
                "state": {
                    "joint_pos": np.array(
                        [0.1 * math.sin(phase), 0.1 * math.cos(phase)]
                    ),
                    "depth": depth,
                    "wrench": np.array([0.0, 0.0, 2 + math.sin(phase), 0.1, 0.2, 0.3]),
                },
                "instruction": config.get("instruction", "Synthetic sensor checkout"),
                "units": {
                    "depth": "mm",
                    "wrench": ["N", "N", "N", "N*m", "N*m", "N*m"],
                },
            }

    yield records()

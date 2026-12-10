"""Explicit CPU fixture, with shared wire and native conversions. No simulation claims."""

from pathlib import Path
import json
import os

import numpy as np

from .configuration import RunConfig
from .contracts import ACTION_KEYS, CAMERAS, native_observation, native_outcome
from lia_workbench.record.storage import atomic_json
from .protocol import RemoteError


def synthetic_description():
    return {
        "low": [-2.0] * 6 + [0.0] + [-2.0] * 6 + [0.0],
        "high": [2.0] * 6 + [1.0] + [2.0] * 6 + [1.0],
        "cameras": {n: [480, 640, 3] for n in CAMERAS},
        "control_hz": 25.0,
        "step_limit": 3,
        "task": "synthetic",
        "identity": {"synthetic": True},
        "synthetic": True,
    }


class SyntheticBackend:
    def __init__(self, config: RunConfig, native_dir: Path):
        self.config, self.native_dir = config, native_dir
        self.count = 0
        self.layout_id = None
        self.closed = False
        self.state = None
        result = native_dir / "_result.json"
        self.details = (
            json.loads(result.read_text())["details"] if result.exists() else {}
        )
        self.native_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(
            self.native_dir / "source.json", synthetic_description()["identity"]
        )
        atomic_json(self.native_dir / "resolved-config.json", {"synthetic": True})

    def describe(self):
        return synthetic_description()

    def _observation(self):
        raw = {
            "vision": {
                n: {"color": np.full((480, 640, 3), self.count, dtype=np.uint8)}
                for n in CAMERAS
            },
            "state": {
                **self.state,
                "left_ee_pose": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                "right_ee_pose": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            },
            "instruction": "synthetic contract fixture",
            "success": True,
            "score": 100,
            "privileged_state": {"target": "must never reach policy"},
        }
        return native_observation(
            raw, self.count * 0.04, {k: "synthetic" for k in self.state}
        )

    def reset(self, layout_id, inspect_seed):
        if layout_id in json.loads(
            os.environ.get("LIA_ROBODOJO_SYNTHETIC_EXCLUSIONS", "[]")
        ):
            raise RemoteError(
                "unstable_layout", "synthetic layout exclusion fixture", True
            )
        self.count, self.layout_id = 0, layout_id
        self.state = dict(
            zip(
                ACTION_KEYS,
                (np.zeros(6), np.array([0.5]), np.zeros(6), np.array([0.5])),
            )
        )
        atomic_json(
            self.native_dir / "layouts" / f"{layout_id}.json",
            {"synthetic": True, "layout_id": layout_id},
        )
        return {
            "observation": self._observation(),
            "metadata": {
                "layout_id": layout_id,
                "inspect_seed": inspect_seed,
                "benchmark_seed": self.config.benchmark_seed,
                "synthetic": True,
            },
        }

    def step(self, action):
        self.state = action
        self.count += 1
        outcome = native_outcome(
            done=self.count == 3,
            success=False,
            action_count=self.count,
            step_limit=3,
            score_percent=37.5,
            reward=0.0,
        )
        outcome.update(
            layout_id=self.layout_id,
            physics_step=self.count * 10,
            physics_steps=10,
            sim_dt=0.004,
            synthetic=True,
            benchmark_seed=self.config.benchmark_seed,
        )
        if outcome["complete"]:
            index = len(self.details)
            self.details[str(index)] = {
                "layout_id": self.layout_id,
                "success": outcome["success"],
                "score": outcome["score"],
            }
            atomic_json(
                self.native_dir / "_result.json",
                {
                    "eval_time": len(self.details),
                    "success_rate": 0.0,
                    "score": 37.5,
                    "details": self.details,
                },
            )
            for name in CAMERAS:
                (self.native_dir / f"episode_{index:07d}_{name}_fail.mp4").write_bytes(
                    b"synthetic video placeholder\n"
                )
        return {"observation": self._observation(), "outcome": outcome}

    def abort(self, reason):
        return {"complete": False, "reason": reason}

    def close(self):
        self.closed = True

"""Pinned RTC training model with EXPO's multi-candidate zero-prefix sampler."""

import dataclasses
import hashlib
import json
from pathlib import Path

import flax.nnx as nnx
from openpi.models.pi0 import Pi0 as ExpoPi0

from .checkpoint_runtime.pi0 import Pi0
from .checkpoint_runtime.pi0_config import Pi0Config


def identity(checkpoint):
    root = Path(checkpoint)
    document = json.loads((root / "deployment_identity.json").read_text())
    plan = document["run_metadata"]["pi05-plan.json"]
    values = plan["values"]
    if (
        plan["module"],
        plan["training_mode"],
        values["action_semantics"],
        values["rtc_max_delay"],
        values["action_horizon"],
    ) != (
        "company_tasks.pi05.cup_grasping.baseline.cup_single_franka_fullft_v1",
        "fullft",
        "delta",
        10,
        50,
    ):
        raise ValueError("expected compatible single-Franka RTC delta checkpoint")
    runtime = Path(__file__).with_name("checkpoint_runtime")
    manifest = json.loads((runtime / "source_manifest.json").read_text())
    for name in ("pi0.py", "pi0_config.py", "gemma.py"):
        entry = manifest["files"][name]
        if (
            hashlib.sha256((runtime / name).read_bytes()).hexdigest()
            != entry["local_sha256"]
        ):
            raise ValueError("pinned RTC runtime integrity failure")
        if (
            plan["runtime"]["source_lock"].get(entry["training_path"])
            != entry["source_sha256"]
        ):
            raise ValueError(
                "checkpoint training runtime differs from pinned RTC: " + name
            )
    supervision = manifest["files"]["action_supervision.py"]
    if (
        plan["runtime"]["task_lock"].get(supervision["training_path"])
        != supervision["source_sha256"]
    ):
        raise ValueError("checkpoint action supervision differs from pinned RTC")
    return values


class ExpoRTCModel(Pi0):
    sample_actions = ExpoPi0.sample_actions


@dataclasses.dataclass(frozen=True)
class ExpoRTCConfig(Pi0Config):
    def create(self, rng):
        return ExpoRTCModel(self, rngs=nnx.Rngs(rng))

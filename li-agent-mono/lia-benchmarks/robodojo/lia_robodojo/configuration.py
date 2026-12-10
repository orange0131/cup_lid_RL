"""Typed headless run configuration and integration revision identity."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import os
from pathlib import Path
import re

import numpy as np
import yaml

UPSTREAM_COMMIT = "cb2a37d58dbbeb2777b0c2b30e97ecb8ab91095c"
SUBMODULE_PINS = {
    "XPolicyLab": "53c5da5a01bc720d1cf0e6ab6ed212e8cef0eda2",
    "third_party/IsaacLab": "afca7b09d60d8beb9c1cb28b43066499940b969b",
    "third_party/curobo": "d17b54ce32cba095c0b000c4c58777075d11de0e",
}
ASSET_REPO = "RoboDojo-Benchmark/RoboDojo"
ASSET_REVISION = "35efbc7dedfdbeeb6e95fb749bd885d73d483e41"


PROFILES = {
    "official51": {
        "python": "3.11.15",
        "packages": {
            "isaacsim": "5.1.0.0",
            "torch": "2.7.0+cu128",
            "numpy": "1.26.0",
            "warp-lang": "1.11.0",
        },
    },
    "isaac61": {
        "python": "3.12.14",
        "packages": {
            "isaacsim": "6.1.0.0",
            "torch": "2.11.0+cu128",
            "numpy": "2.3.1",
            "warp-lang": "1.17.0",
        },
    },
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bridge_identity() -> dict:
    import lia_robodojo
    import lia_workbench

    package = Path(lia_robodojo.__file__).resolve().parent
    shared = Path(lia_workbench.__file__).resolve().parent
    digest = hashlib.sha256()
    roots = (
        ("lia_robodojo", package),
        ("lia_workbench/record", shared / "record"),
        ("lia_workbench/transport", shared / "transport"),
    )
    for name, root in roots:
        for path in sorted(root.rglob("*.py")):
            digest.update((name + "/" + path.relative_to(root).as_posix()).encode())
            digest.update(path.read_bytes())
    return {
        "package": "lia-benchmark-robodojo",
        "version": importlib.metadata.version("lia-benchmark-robodojo"),
        "workbench": importlib.metadata.version("lia-workbench"),
        "inspect_robots": importlib.metadata.version("inspect-robots"),
        "code_sha256": digest.hexdigest(),
    }


@dataclass(frozen=True)
class RunConfig:
    source_root: str = ".runtime/robodojo/source"
    worker_python: str = ".runtime/robodojo/venv/bin/python"
    task: str = "stack_bowls"
    benchmark_seed: int = 0
    layout_ids: tuple[int, ...] = (0,)
    run_id: str = ""
    output_root: str = "outputs/robodojo"
    model_reference: str = "lia/deterministic-hold-v1"
    action_mode: str = "joint"
    timeout_s: float = 120
    startup_timeout_s: float = 300
    inspect_eval_seed: int = 0
    synthetic: bool = False
    runtime_profile: str = "official51"

    def __post_init__(self):
        if self.runtime_profile not in PROFILES:
            raise ValueError(f"unsupported runtime_profile: {self.runtime_profile}")
        if self.action_mode != "joint":
            raise ValueError(
                "only joint action mode is supported; native EE uses absolute wxyz quaternions"
            )
        if self.benchmark_seed not in (0, 1, 2):
            raise ValueError("official benchmark seeds are 0, 1, 2")
        if not self.layout_ids or len(set(self.layout_ids)) != len(self.layout_ids):
            raise ValueError("layout_ids must be non-empty and unique")
        if any(type(v) is not int or v < 0 for v in self.layout_ids):
            raise ValueError("layout_ids are non-negative native saved-layout indices")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.task):
            raise ValueError("invalid task name")
        if self.run_id and not re.fullmatch(r"[A-Za-z0-9_.-]+", self.run_id):
            raise ValueError("invalid run_id")
        if (
            not np.isfinite([self.timeout_s, self.startup_timeout_s]).all()
            or min(self.timeout_s, self.startup_timeout_s) <= 0
        ):
            raise ValueError("worker deadlines must be finite and positive")
        if not self.model_reference:
            raise ValueError("model_reference is required for run identity")
        if type(self.inspect_eval_seed) is not int:
            raise ValueError("inspect_eval_seed must be an integer")
        if self.run_id in (".", ".."):
            raise ValueError("run_id must name a run, not a parent directory")

    @classmethod
    def load(cls, path: str | Path, **overrides) -> RunConfig:
        data = yaml.safe_load(Path(path).read_text()) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        if "layout_ids" in data:
            data["layout_ids"] = tuple(data["layout_ids"])
        return cls(**data)

    def resolved(self) -> RunConfig:
        data = asdict(self)
        for key in ("source_root", "output_root"):
            data[key] = str(Path(data[key]).resolve())
        # Resolving a venv's Python symlink selects its base interpreter and
        # silently loses all environment packages. Preserve the executable path.
        data["worker_python"] = os.path.abspath(
            os.path.expanduser(data["worker_python"])
        )
        return RunConfig(**data)

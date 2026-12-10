"""Validate simulator/overlay pins without importing or starting Kit."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys

from lia_robodojo.runtime import PROFILES, check_runtime
from lia_robodojo.runtime import (
    expected_packages,
    installed_distributions,
    validate_runtime_audit,
)

from lia_robodojo.runtime import workspace_root

ROOT = workspace_root()

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("lock", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--runtime-profile", choices=PROFILES, default="official51")
args = parser.parse_args()
expected = expected_packages(args.runtime_profile)
if args.runtime_profile == "isaac61":
    expected.update(websockets="14.2", pillow="11.3.0", h5py="3.14.0", packaging="26.0")
    exceptions = [
        "Pinned IsaacLab declares numpy<2; this explicit SDK 6 port uses its unchanged SDK's numpy==2.3.1.",
        "Pinned IsaacLab declares pillow==11.0.0 and Starlette==0.49.1; no Lab HTTP server is used.",
        "The private overlay uses pillow==11.3.0 (viser requires <12); SDK distribution remains unchanged.",
    ]
else:
    expected.update(websockets="12.0", starlette="0.45.3", h5py="3.11.0")
    exceptions = [
        "IsaacLab declares starlette==0.49.1; Isaac 5.1's FastAPI needs 0.45.3. No Lab HTTP server is used."
    ]
versions = {name: metadata.version(name) for name in expected}
check_runtime(args.runtime_profile, platform.python_version(), versions)
for name, version in expected.items():
    if versions[name] != version:
        raise SystemExit(
            f"{name} differs from the pinned runtime: {versions[name]} != {version}"
        )
# Resolve distribution precedence explicitly when an overlay shadows SDK packages.
packages = {
    d.metadata["Name"]: metadata.version(d.metadata["Name"])
    for d in metadata.distributions()
}
receipt = {
    "runtime_profile": args.runtime_profile,
    "python": platform.python_version(),
    "platform": platform.platform(),
    "prefix": sys.prefix,
    "base_prefix": sys.base_prefix,
    "packages": packages,
    "expected": expected,
    "lock_sha256": hashlib.sha256(args.lock.read_bytes()).hexdigest(),
    "pixi_lock_sha256": hashlib.sha256((ROOT / "pixi.lock").read_bytes()).hexdigest(),
    "dependency_exceptions": exceptions,
}
receipt["distributions"] = installed_distributions()
validate_runtime_audit(
    args.runtime_profile,
    receipt,
    receipt["distributions"],
    source_root=args.output.resolve().parent / "source",
    python_version=platform.python_version(),
    lock_sha256=receipt["lock_sha256"],
    pixi_lock_sha256=receipt["pixi_lock_sha256"],
)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
print(
    json.dumps(
        {
            "status": "passed",
            "python": receipt["python"],
            "versions": expected,
            "runtime_profile": args.runtime_profile,
            "lock_sha256": receipt["lock_sha256"],
        },
        indent=2,
    )
)

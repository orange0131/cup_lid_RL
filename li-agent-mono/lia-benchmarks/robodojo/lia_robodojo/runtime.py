"""Own pinned source preparation and dependency verification for each isolated runtime."""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from urllib.parse import unquote, urlparse

import lia_workbench
import lia_robodojo

from lia_workbench.record.storage import atomic_json

from .configuration import PROFILES, SUBMODULE_PINS, UPSTREAM_COMMIT, file_hash
from .assets import asset_identity


def workspace_root() -> Path:
    """Find checkout resources by their sentinels, including an explicit installed-wheel override."""
    override = os.environ.get("LIA_WORKBENCH_ROOT")
    candidates = (
        [Path(override).resolve()]
        if override
        else Path(lia_robodojo.__file__).resolve().parents
    )
    for root in candidates:
        if (root / "pixi.lock").is_file() and (
            root / "data/benchmarks/robodojo/environment-only.patch"
        ).is_file():
            return root
    raise FileNotFoundError(
        "RoboDojo runtime resources require a Lia checkout; set LIA_WORKBENCH_ROOT to its root"
    )


def runtime_data_directory() -> Path:
    return workspace_root() / "data/benchmarks/robodojo"


def worker_environment(
    *, source_root: Path | None = None, synthetic: bool = False
) -> dict[str, str]:
    """Make the installed bridge available to a separate interpreter without installing Inspect there."""
    env = os.environ.copy()
    package_root = Path(lia_robodojo.__file__).resolve().parent.parent
    shared_root = Path(lia_workbench.__file__).resolve().parent.parent
    if not synthetic and not all(
        (root / "pyproject.toml").is_file() for root in (package_root, shared_root)
    ):
        raise ValueError(
            "native workers require an editable lia-benchmark-robodojo and lia-workbench checkouts; wheel execution supports CPU fixtures"
        )
    paths = [str(package_root), str(shared_root)]
    if source_root is not None:
        source = source_root.resolve()
        paths.extend((str(source), str(source / "XPolicyLab")))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMNI_KIT_ACCEPT_EULA="YES",
        ACCEPT_EULA="Y",
        PRIVACY_CONSENT="Y",
    )
    return env


def check_runtime(profile: str, python_version: str, versions: dict) -> None:
    if profile not in PROFILES:
        raise ValueError(f"unsupported runtime_profile: {profile}")
    expected = PROFILES[profile]
    if python_version != expected["python"]:
        raise ValueError(
            f"{profile} requires Python {expected['python']}; got {python_version}"
        )
    for name, version in expected["packages"].items():
        if versions.get(name) != version:
            raise ValueError(
                f"{profile} requires {name}=={version}; got {versions.get(name)}"
            )


def runtime_support(profile: str, task: dict) -> str | None:
    if profile not in PROFILES:
        raise ValueError(f"unsupported runtime_profile: {profile}")
    if profile == "isaac61" and "Garment" in task["physics_sections"]:
        return (
            "Isaac 6 removed particle cloth / SingleClothPrim used by the official task"
        )
    return None


def check_source_profile(profile: str, identity: dict) -> None:
    if identity.get("extension_sha256") != file_hash(
        runtime_data_directory() / "environment-only.patch"
    ):
        raise ValueError(
            "prepared environment-only patch differs from the current bridge; reprepare source"
        )
    if identity.get("runtime_profile", "official51") != profile:
        raise ValueError(
            "prepared source runtime_profile differs from the configured worker"
        )
    patch = identity.get("compatibility_patch_sha256")
    if profile == "isaac61":
        expected = file_hash(runtime_data_directory() / "isaac61-compat.patch")
        if patch != expected:
            raise ValueError(
                "Isaac 6.1 source compatibility patch differs from the verified bridge"
            )
    elif patch is not None:
        raise ValueError(
            "official51 source must not include the SDK 6 compatibility patch"
        )


FORK_PATHS = {
    "isaaclab": "third_party/IsaacLab/source/isaaclab",
    "isaaclab-assets": "third_party/IsaacLab/source/isaaclab_assets",
    "isaaclab-tasks": "third_party/IsaacLab/source/isaaclab_tasks",
    "isaaclab-contrib": "third_party/IsaacLab/source/isaaclab_contrib",
    "nvidia-curobo": "third_party/curobo",
}


def expected_packages(profile):
    expected = {
        **PROFILES[profile]["packages"],
        "isaaclab": "0.54.3",
        "isaaclab-assets": "0.2.4",
        "isaaclab-tasks": "0.11.14",
        "viser": "0.2.7",
        "nvidia-curobo": "0.0+lia.d17b54c",
    }
    if profile == "isaac61":
        expected.update(
            websockets="14.2", pillow="11.3.0", h5py="3.14.0", packaging="26.0"
        )
        expected["isaaclab-contrib"] = "0.0.2"
    else:
        expected.update(websockets="12.0", starlette="0.45.3", h5py="3.11.0")
    return expected


def installed_distributions():
    names = {
        re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower()
        for d in metadata.distributions()
    }
    result = {}
    for name in sorted(names):
        # Resolve the effective distribution, including overlay precedence.
        dist = metadata.distribution(name)
        direct = dist.read_text("direct_url.json")
        result[name] = {
            "version": dist.version,
            "direct_url": json.loads(direct) if direct else None,
            "metadata_sha256": hashlib.sha256(
                dist.read_text("METADATA").encode()
            ).hexdigest(),
        }
    return result


def validate_runtime_audit(
    profile,
    audit,
    current,
    *,
    source_root,
    python_version,
    lock_sha256,
    pixi_lock_sha256,
):
    if (
        audit.get("runtime_profile") != profile
        or audit.get("python") != python_version
        or audit.get("lock_sha256") != lock_sha256
        or audit.get("pixi_lock_sha256") != pixi_lock_sha256
        or audit.get("distributions") != current
    ):
        raise ValueError("runtime installation differs from its locked audit")
    versions = {name: value["version"] for name, value in current.items()}
    check_runtime(profile, python_version, versions)
    for name, version in expected_packages(profile).items():
        if versions.get(name) != version:
            raise ValueError(
                f"runtime requires {name}=={version}; got {versions.get(name)}"
            )
    for name, relative in FORK_PATHS.items():
        if name == "isaaclab-contrib" and profile == "official51":
            continue
        origin = current[name].get("direct_url") or {}
        url = urlparse(origin.get("url", ""))
        if (
            url.scheme != "file"
            or url.netloc
            or not origin.get("dir_info", {}).get("editable")
            or Path(unquote(url.path)).resolve()
            != (Path(source_root) / relative).resolve()
        ):
            raise ValueError(
                f"runtime {name} is not the verified editable official fork"
            )


def verify_installation(profile: str, source_root: Path) -> dict:
    """Fail before launching Kit if the active worker differs from its locked installation."""
    current = installed_distributions()
    audit_path = Path(sys.prefix).parent / "runtime-audit.json"
    audit = json.loads(audit_path.read_text())
    lock_name = "isaac61.lock" if profile == "isaac61" else "runtime.lock"
    validate_runtime_audit(
        profile,
        audit,
        current,
        source_root=source_root,
        python_version=platform.python_version(),
        lock_sha256=file_hash(runtime_data_directory() / lock_name),
        pixi_lock_sha256=file_hash(workspace_root() / "pixi.lock"),
    )
    return {
        "profile": profile,
        "python": platform.python_version(),
        "packages": {name: dist["version"] for name, dist in current.items()},
        "audit": audit,
        "audit_sha256": file_hash(audit_path),
    }


def source_identity(root: str | Path) -> dict:
    root = Path(root)
    if (root / "PREPARATION_FAILED").exists():
        raise ValueError(
            "runtime source preparation failed; prepare a new complete tree"
        )
    manifest = root / "lia-source.json"
    if manifest.exists():
        result = json.loads(manifest.read_text())
        actual_assets = asset_identity(root / "Assets")
        if any(result.get(key) != value for key, value in actual_assets.items()):
            raise ValueError(
                "prepared source asset identity differs from the verified pinned assets; reprepare source"
            )
        if (
            result["upstream_commit"] != UPSTREAM_COMMIT
            or result["submodules"] != SUBMODULE_PINS
        ):
            raise ValueError("runtime source pins do not match Lia integration")
        if file_hash(root / "src/eval_client/eval_env.py") != result["eval_env_sha256"]:
            raise ValueError("runtime source extension changed after preparation")
        files = root / "lia-files.json"
        if result.get("source_tree_sha256") != file_hash(files):
            raise ValueError(
                "runtime source content manifest changed after preparation"
            )
        for name, digest in json.loads(files.read_text()).items():
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()) or file_hash(path) != digest:
                raise ValueError(f"runtime source changed after preparation: {name}")
        return result
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"RoboDojo requires {UPSTREAM_COMMIT}; got {commit}")
    return {"upstream_commit": commit, "submodules": SUBMODULE_PINS}


def prepare_source(
    checkout: Path,
    destination: Path,
    patch: Path,
    assets: Path,
    *,
    runtime_profile="official51",
) -> dict:
    checkout, destination, patch, assets = (
        p.resolve() for p in (checkout, destination, patch, assets)
    )
    if destination.exists():
        raise FileExistsError(f"runtime source already exists: {destination}")
    if runtime_profile not in PROFILES:
        raise ValueError(f"unsupported runtime_profile: {runtime_profile}")
    verified_assets = asset_identity(assets)
    compatibility_patch = (
        runtime_data_directory() / "isaac61-compat.patch"
        if runtime_profile == "isaac61"
        else None
    )
    pins = {"": UPSTREAM_COMMIT, **SUBMODULE_PINS}
    for name, expected in pins.items():
        repo = checkout / name
        actual = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != expected:
            raise ValueError(f"source pin mismatch for {name or 'RoboDojo'}: {actual}")
        # Ignore untracked assets / build products but never export an edited tracked file.
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "diff",
                "--exit-code",
                "HEAD",
                "--",
                ".",
                ":(exclude)third_party",
                ":(exclude)XPolicyLab",
            ],
            check=True,
        )
    destination.mkdir(parents=True)
    try:
        for name in pins:
            output = destination / name
            output.mkdir(parents=True, exist_ok=True)
            archive = subprocess.Popen(
                ["git", "-C", str(checkout / name), "archive", "HEAD"],
                stdout=subprocess.PIPE,
            )
            try:
                subprocess.run(
                    ["tar", "-x", "-C", str(output)], stdin=archive.stdout, check=True
                )
            finally:
                archive.stdout.close()
            if archive.wait() != 0:
                raise RuntimeError(f"git archive failed for {name}")
        subprocess.run(
            ["git", "apply", "--check", str(patch)], cwd=destination, check=True
        )
        subprocess.run(["git", "apply", str(patch)], cwd=destination, check=True)
        if compatibility_patch is not None:
            subprocess.run(
                ["git", "apply", "--check", str(compatibility_patch)],
                cwd=destination,
                check=True,
            )
            subprocess.run(
                ["git", "apply", str(compatibility_patch)], cwd=destination, check=True
            )
        hashes = {
            str(p.relative_to(destination)): file_hash(p)
            for p in sorted(destination.rglob("*"))
            if p.is_file() and not p.is_symlink()
        }
        atomic_json(destination / "lia-files.json", hashes)
        (destination / "Assets").symlink_to(assets, target_is_directory=True)
        identity = {
            "upstream_commit": UPSTREAM_COMMIT,
            "submodules": SUBMODULE_PINS,
            "extension_sha256": file_hash(patch),
            "eval_env_sha256": file_hash(destination / "src/eval_client/eval_env.py"),
            "source_tree_sha256": file_hash(destination / "lia-files.json"),
            "runtime_profile": runtime_profile,
            **verified_assets,
        }
        if compatibility_patch is not None:
            identity["compatibility_patch_sha256"] = file_hash(compatibility_patch)
        (destination / "lia-source.json").write_text(
            json.dumps(identity, indent=2) + "\n"
        )
        return identity
    except BaseException:
        # Leave the failed tree for diagnosis; never silently use a partial preparation.
        (destination / "PREPARATION_FAILED").touch()
        raise

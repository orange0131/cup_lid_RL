"""Local lid-only EXPO catalog and inference identity checks."""

from functools import lru_cache
import json
import re

from .model import CAMERAS, WINDOW
from .replay import REWARD_VERSION
from .setup import IDENTITY, LOCAL, sha

POLICIES = LOCAL / "policies"
BASE = {"id": "base", "version": None, "label": "原版 14999（关闭 RL）"}


def _description(digest, version):
    return {
        "id": digest,
        "version": version,
        "label": f"EXPO-{version} · {digest[:10]}",
    }


def validate_manifest(manifest):
    s = manifest["settings"]
    if not (
        manifest["identity"] == IDENTITY
        and manifest.get("reward_version") == REWARD_VERSION
        and type(manifest["version"]) is int
        and manifest["version"] > 0
        and type(manifest["vla_step"]) is int
        and s["action_dim"] == 58
        and s["replan_steps"] == WINDOW
        and tuple(s["critic_camera_keys"]) == CAMERAS
        and s["edit_scale"] == 0.02
        and not s["edit_action_xyzg"]
        and s["N"] == s["n_edit_samples"] == 8
    ):
        raise ValueError("Wrong EXPO policy contract")


@lru_cache(maxsize=256)
def _inspect(path, stamp):
    # Read tensor descriptors only. The actor verifies the entire file before loading.
    from safetensors import safe_open

    with safe_open(str(path), framework="np") as archive:
        manifest = json.loads((archive.metadata() or {})["manifest"])
        validate_manifest(manifest)
        if {k.split("/", 1)[0] for k in archive.keys()} != {
            "vla",
            "encoder",
            "editor",
            "critic",
        }:
            raise ValueError("Incomplete EXPO snapshot")
    version = manifest["version"]
    if path.stem.startswith("expo-"):
        if path.stem != f"expo-{version}":
            raise ValueError("EXPO filename and version differ")
        digest = sha(path)
    else:
        digest = path.stem
    return _description(digest, version)


def _entries():
    from safetensors import SafetensorError

    for path in sorted(POLICIES.glob("*.safetensors")):
        if not re.fullmatch(r"[a-f0-9]{64}|expo-[0-9]+", path.stem):
            continue
        try:
            if path.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
            yield (
                _inspect(
                    path,
                    (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
                ),
                path,
            )
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            SafetensorError,
        ):
            # One incomplete or incompatible download must not hide good snapshots.
            continue


def catalog():
    found = {item["id"]: item for item, _ in _entries()}
    return [BASE, *sorted(found.values(), key=lambda item: -item["version"])]


def resolve(policy_id):
    if policy_id == "base":
        return BASE, None
    if isinstance(policy_id, str) and re.fullmatch("[a-f0-9]{64}", policy_id):
        for item, path in _entries():
            if item["id"] == policy_id:
                return item, path
    raise ValueError("盖杯 RL 权重缺失或不兼容，请刷新列表后重新选择")


def configure(env, selection):
    env.pop("DUAL_WEIGHTS", None)
    env["DUAL_POLICY"] = selection["id"]
    if selection["id"] != "base":
        env["DUAL_WEIGHTS"] = str(selection["path"])


def confirmed(metadata, selection):
    if not isinstance(metadata, dict):
        raise ValueError("推理端未返回有效权重信息")
    digest = metadata.get("dual_policy")
    version = metadata.get("expo_version")
    if (
        digest != selection["id"]
        or version != selection["version"]
        or (digest != "base" and type(version) is not int)
    ):
        raise ValueError("推理端返回的盖杯权重与所选版本不符")
    if digest == "base":
        return BASE
    return _description(digest, version)

"""Index only official assets; download exact pinned filenames through hf."""

from __future__ import annotations

import fnmatch
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from .configuration import ASSET_REPO, ASSET_REVISION, file_hash
from lia_workbench.record.storage import atomic_json

# Canonical inventory obtained from the pinned Hub tree. File ordering and JSON
# whitespace are excluded; paths, sizes and both native checksum types are pinned.
ASSET_INDEX_SHA256 = "588b47f9018185c50c439ec8d7803d2f9efa2585c0eceecbb1a0ce27182fceb4"


def index_fingerprint(index):
    value = {**index, "files": sorted(index["files"], key=lambda f: f["path"])}
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _file_stat(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino]


def _verify_file(destination, item):
    path = destination / item["path"]
    if (
        not item["path"].startswith("Assets/")
        or ".." in Path(item["path"]).parts
        or not path.resolve().is_relative_to(destination.resolve())
    ):
        raise ValueError("asset index contains an invalid path")
    if path.stat().st_size != item["size"] or (
        item["sha256"] and file_hash(path) != item["sha256"]
    ):
        raise ValueError(f"asset checksum mismatch: {path}")
    if not item["sha256"]:
        digest = hashlib.sha1(f"blob {item['size']}\0".encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != item["blob_id"]:
            raise ValueError(f"asset Git blob checksum mismatch: {path}")
    return _file_stat(path)


def asset_identity(assets: Path) -> dict:
    """Require full verified pinned coverage; rehash every file whose stat changed.

    The cache avoids reading 41 GB at every episode. Size, nanosecond mtime and
    ctime, inode and device changes all invalidate it, including restored mtimes.
    Receipts are local verification caches, not a trust boundary against an actor
    deliberately forging both files and receipts.
    """
    destination = assets.resolve().parent
    cache_path = destination / "lia-assets-verified.json"
    if not cache_path.is_file():
        raise ValueError(
            "native rollout requires a fully verified asset inventory; run assets --verify-only"
        )
    cache = json.loads(cache_path.read_text())
    index = cache["index"]
    if (
        index["repo"] != ASSET_REPO
        or index["revision"] != ASSET_REVISION
        or index_fingerprint(index) != ASSET_INDEX_SHA256
    ):
        raise ValueError(
            "verified asset inventory does not match the pinned official index"
        )
    changed = False
    for item in index["files"]:
        path = destination / item["path"]
        if not path.resolve().is_relative_to(assets.resolve()):
            raise ValueError("verified asset path escapes the asset root")
        if cache["stats"].get(item["path"]) != _file_stat(path):
            cache["stats"][item["path"]] = _verify_file(destination, item)
            changed = True
    if changed:
        atomic_json(cache_path, cache)
    return {
        "asset_repo": ASSET_REPO,
        "asset_revision": ASSET_REVISION,
        "asset_index_sha256": ASSET_INDEX_SHA256,
        "asset_files": len(index["files"]),
        "asset_bytes": sum(item["size"] for item in index["files"]),
    }


def index_assets(path: Path) -> dict:
    from huggingface_hub import HfApi

    files = []
    for item in HfApi().list_repo_tree(
        ASSET_REPO,
        repo_type="dataset",
        revision=ASSET_REVISION,
        path_in_repo="Assets",
        recursive=True,
    ):
        if hasattr(item, "blob_id"):
            lfs = getattr(item, "lfs", None)
            files.append(
                {
                    "path": item.path,
                    "size": item.size,
                    "sha256": lfs.sha256 if lfs else None,
                    "blob_id": item.blob_id,
                }
            )
    result = {"repo": ASSET_REPO, "revision": ASSET_REVISION, "files": files}
    atomic_json(path, result)
    return result


def download_assets(
    index_path: Path, destination: Path, *, patterns=("Assets/*",), dry_run=False
):
    index = json.loads(index_path.read_text())
    if index["repo"] != ASSET_REPO or index["revision"] != ASSET_REVISION:
        raise ValueError("asset index is from a different repository or revision")
    files = [
        f
        for f in index["files"]
        if any(fnmatch.fnmatchcase(f["path"], p) for p in patterns)
    ]
    if not files:
        raise ValueError("asset selection is empty")
    if any(
        not f["path"].startswith("Assets/") or ".." in Path(f["path"]).parts
        for f in files
    ):
        raise ValueError("asset index contains an invalid path")
    size = sum(f["size"] for f in files)
    destination.mkdir(parents=True, exist_ok=True)
    if size > shutil.disk_usage(destination).free:
        raise OSError(
            f"selected assets need {size} bytes, exceeding available disk space"
        )
    if dry_run:
        return {"files": len(files), "bytes": size, "revision": ASSET_REVISION}
    hf = shutil.which("hf")
    if not hf:
        raise FileNotFoundError("install the hf CLI to download pinned official assets")
    # Passing exact filenames avoids traversing the repository's training datasets.
    for start in range(0, len(files), 128):
        batch = files[start : start + 128]
        subprocess.run(
            [
                hf,
                "download",
                ASSET_REPO,
                *[f["path"] for f in batch],
                "--type",
                "dataset",
                "--revision",
                ASSET_REVISION,
                "--local-dir",
                str(destination),
                "--max-workers",
                "16",
            ],
            check=True,
        )
        print(f"assets: {min(start + 128, len(files))}/{len(files)}", flush=True)
    return verify_assets(index_path, destination, patterns=patterns)


def verify_assets(index_path: Path, destination: Path, *, patterns=("Assets/*",)):
    index = json.loads(index_path.read_text())
    if index["repo"] != ASSET_REPO or index["revision"] != ASSET_REVISION:
        raise ValueError("asset index is from a different repository or revision")
    files = [
        f
        for f in index["files"]
        if any(fnmatch.fnmatchcase(f["path"], p) for p in patterns)
    ]
    if not files or len({f["path"] for f in files}) != len(files):
        raise ValueError("asset selection is empty or contains duplicate paths")
    size = sum(f["size"] for f in files)
    stats = {f["path"]: _verify_file(destination, f) for f in files}
    if (
        len(files) == len(index["files"])
        and index_fingerprint(index) == ASSET_INDEX_SHA256
    ):
        atomic_json(
            destination / "lia-assets-verified.json", {"index": index, "stats": stats}
        )
    receipt = {
        "repo": ASSET_REPO,
        "revision": ASSET_REVISION,
        "patterns": list(patterns),
        "files": len(files),
        "bytes": size,
        "index_sha256": file_hash(index_path),
    }
    receipt["paths"] = [f["path"] for f in files]
    selection = hashlib.sha256("\n".join(receipt["paths"]).encode()).hexdigest()[:16]
    # Each verified selection has its own receipt; concurrent downloads cannot
    # overwrite one another's coverage. A full download creates a full receipt.
    atomic_json(destination / f"lia-assets-{selection}.json", receipt)
    return receipt


def robot_configurations(source: Path, *, write: bool = False) -> dict:
    """Use the official path templates with the canonical asset installation root.

    Downloaded templates stay intact. Generated paths depend on the installation
    directory. SDK profiles can share assets without rewriting each other's
    paths; relocating the actual assets requires regeneration.
    """
    source = source.resolve()
    asset_root = (source / "Assets").resolve().parent
    templates = sorted((source / "Assets/Robots").rglob("*_tmp.yml"))
    if not templates:
        raise ValueError(
            "official robot templates missing; download pinned Assets first"
        )
    files = {}
    for template in templates:
        target = template.with_name(template.name.replace("_tmp.yml", ".yml"))
        content = template.read_text()
        resolved = content.replace("${ASSETS_PATH}", str(asset_root)).replace(
            "$ASSETS_PATH", str(asset_root)
        )
        if write:
            target.write_text(resolved)
        if not target.is_file() or target.read_text() != resolved:
            raise ValueError(
                f"missing or stale robot config {target}; run lia-robodojo prepare-assets"
            )
        files[str(target.relative_to(source))] = {
            "template_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "configured_sha256": hashlib.sha256(resolved.encode()).hexdigest(),
        }
    result = {
        "files": files,
        "runtime_root": str(source),
        "asset_root": str(asset_root),
        "count": len(files),
    }
    if write:
        atomic_json(source / "lia-robot-configs.json", result)
    return result

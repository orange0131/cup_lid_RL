"""Prepare pinned LIBERO simulation assets; existing local checkouts require no network.

This tool handles static source assets only, not Policy code or model weights.
The importer also accepts extracted asset directories directly without Git.
"""

import argparse
import os
from pathlib import Path
import subprocess


def prepare(name, url, commit, folder, *, download=False):
    """Reuse a pinned local checkout; network is opt-in and only for missing paths."""
    if not folder.exists() or (folder.is_dir() and not any(folder.iterdir())):
        if not download:
            raise FileNotFoundError(
                f"{name}: local checkout missing: {folder}; supply its local path or use --download"
            )
        folder.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", url, str(folder)],
            check=True,
            env=env,
        )
        subprocess.run(
            ["git", "-C", str(folder), "fetch", "origin", commit], check=True, env=env
        )
        subprocess.run(
            ["git", "-C", str(folder), "checkout", "--detach", commit],
            check=True,
            env=env,
        )
    if not (folder / ".git").exists():
        raise RuntimeError(
            f"{name}: expected a Git checkout at {folder}; extracted assets can be passed directly to the importer"
        )
    actual = subprocess.check_output(
        ["git", "-C", str(folder), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(folder), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    )
    if actual != commit or dirty:
        raise RuntimeError(
            f"{name}: local revision/cleanliness differs: {folder}; checkout is left unchanged"
        )
    print("SOURCE_VERIFIED", name, commit, folder.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libero-checkout", type=Path, default=Path(".runtime/LIBERO"))
    parser.add_argument(
        "--robosuite-checkout", type=Path, default=Path(".runtime/robosuite-1.4")
    )
    parser.add_argument(
        "--roboverse-checkout", type=Path, default=Path(".runtime/RoboVerse")
    )
    parser.add_argument(
        "--download", action="store_true", help="download only missing checkouts"
    )
    args = parser.parse_args()
    for name, url, commit, folder in (
        (
            "LIBERO",
            "https://github.com/Lifelong-Robot-Learning/LIBERO.git",
            "f78abd68ee283de9f9be3c8f7e2a9ad60246e95c",
            args.libero_checkout,
        ),
        (
            "robosuite",
            "https://github.com/ARISE-Initiative/robosuite.git",
            "fbee5844ff5632f5b5698e204ec5357ca50be0df",
            args.robosuite_checkout,
        ),
        (
            "RoboVerse",
            "https://github.com/RoboVerseOrg/RoboVerse.git",
            "5f3ec0185d2d3bcb59d53b0bd1f5b0f8a6f2ce14",
            args.roboverse_checkout,
        ),
    ):
        prepare(name, url, commit, folder, download=args.download)


if __name__ == "__main__":
    main()

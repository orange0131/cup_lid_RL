"""Prepare only the pinned OpenPI model source; local-only unless --download is supplied."""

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
        raise RuntimeError(f"{name}: expected a Git checkout at {folder}")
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
    parser.add_argument(
        "--checkout",
        type=Path,
        default=Path(".runtime/openpi"),
        help="existing OpenPI checkout, or download destination",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="download only if the checkout is missing",
    )
    args = parser.parse_args()
    prepare(
        "openpi",
        "https://github.com/Physical-Intelligence/openpi.git",
        "215abfb217dbac7d5f1273282331b9b1866c0479",
        args.checkout,
        download=args.download,
    )


if __name__ == "__main__":
    main()

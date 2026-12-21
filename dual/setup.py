"""Build a disposable deployment overlay without modifying the workstation."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
RUN = "shaketea14999/step-14999"
IDENTITY = "21c947aa6ebb5b190af2aee67fc47fd9eabcce17be5bf71ccf3ed759d3d76e7a"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def setup(source):
    source = source.resolve(strict=True)
    config = source / ".deployment"
    ck = config / "checkpoints" / RUN
    if sha(ck / "deployment_identity.json") != IDENTITY:
        raise ValueError("Unexpected checkpoint identity")
    local = LOCAL / "station"
    local.mkdir(parents=True, exist_ok=True)
    for folder in ("deploy", "packages", "src"):
        subprocess.run(
            [
                "rsync",
                "-a",
                "--exclude=__pycache__",
                "--exclude=.venv",
                "--exclude=.git",
                str(source / folder),
                str(local),
            ],
            check=True,
        )
    for name in ("pyproject.toml", "uv.lock", "README.md", "LICENSE", "LICENSE_GEMMA.txt"):
        shutil.copyfile(source / name, local / name)
    patch = ROOT / "dual/station.patch"
    subprocess.run(["git", "apply", "--no-index", str(patch)], cwd=local, check=True)
    dep = local / ".deployment"
    dep.mkdir(exist_ok=True)
    for link, origin in [
        (local / "dual", ROOT / "dual"),
        (local / ".venv", source / ".venv"),
        (dep / "checkpoints" / RUN, ck),
        *((dep / k, config / k) for k in ("local.env", "full_delta.env", "sharpa_ros_messages")),
    ]:
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(origin.resolve(strict=True))
        if link.resolve() != origin.resolve():
            raise ValueError(f"Different station link: {link}")
    shutil.copytree(config / "collection_homes", dep / "collection_homes", dirs_exist_ok=True)
    s = json.loads((config / "control_last.json").read_text())
    s.update(
        repository=str(local),
        checkpoint=str(ck),
        mode="train-rtc",
        steps=8,
        initialization="home",
        speed="fast",
        record=True,
        camera_policy="require_free",
        training_record="",
        semantics="auto",
        arm_home=str(dep / "collection_homes/yaocha_home.yaml"),
        train_rtc_max_delay=0,
        prompt="Put on the lids and press them firmly into place",
        output=str(LOCAL / "episodes"),
    )
    (dep / "control_last.json").write_text(json.dumps(s, indent=2))
    (LOCAL / "source").write_text(str(source))
    print("Station", local, "checkpoint", ck, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    setup(p.parse_args().source)

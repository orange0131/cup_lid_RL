"""Explicit upload lists. Neither SDKs, calibration, bags nor SSH config are copied."""

import argparse
import os
from pathlib import Path
import re
import subprocess
from .setup import LOCAL, ROOT, RUN, sha, IDENTITY


def manifest(ck):
    paths = sorted(p for p in ck.rglob("*") if p.is_file())
    if not paths or any(p.is_symlink() or not p.resolve().is_relative_to(ck) for p in paths):
        raise ValueError("Unexpected checkpoint files")
    if sha(ck / "deployment_identity.json") != IDENTITY:
        raise ValueError("Wrong base")
    return "".join(f"{sha(p)}  {p.relative_to(ck)}\n" for p in paths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=("bundle", "upload", "push-reviewed", "fetch-policy"))
    args = parser.parse_args()
    station = LOCAL / "station"
    ck = (station / ".deployment/checkpoints" / RUN).resolve()
    if args.op == "bundle":
        (LOCAL / "checkpoint.sha256").write_text(manifest(ck))
        return
    host = os.environ["RL_HOST"]
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", host):
        raise ValueError("Use an SSH host alias")
    dest = os.environ["RL_DIR"]
    if (
        not re.fullmatch(r"/[A-Za-z0-9_/.-]+", dest)
        or ".." in dest.split("/")
        or len(Path(dest).parts) < 3
    ):
        raise ValueError("Specify a dedicated absolute remote directory")

    def ssh(command):
        subprocess.run(["ssh", host, command], check=True)

    def send(root, files, folder, extra=()):
        paths = [str(p.relative_to(root)) for p in files]
        if paths:
            subprocess.run(
                [
                    "rsync",
                    "-rt",
                    "--partial-dir=.partial",
                    *extra,
                    "--from0",
                    "--files-from=-",
                    f"{root}/",
                    f"{host}:{dest}/{folder}/",
                ],
                check=True,
                input=("\0".join(paths) + "\0").encode(),
            )

    if args.op == "fetch-policy":
        name = os.environ["RL_POLICY"]
        digest = os.environ["RL_SHA256"]
        if not re.fullmatch(r"expo-[0-9]+[.]safetensors", name) or not re.fullmatch(
            "[0-9a-f]{64}", digest
        ):
            raise ValueError("Invalid policy name or digest")
        out = LOCAL / "policies"
        out.mkdir(exist_ok=True)
        tmp = out / (digest + ".partial")
        subprocess.run(["rsync", "-t", f"{host}:{dest}/work/{name}", str(tmp)], check=True)
        if sha(tmp) != digest:
            raise ValueError("Policy checksum mismatch")
        tmp.replace(out / (digest + ".safetensors"))
        print(out / (digest + ".safetensors"))
        return
    if args.op == "push-reviewed":
        accepted = LOCAL / "accepted_lid"
        send(
            accepted,
            [
                p
                for p in accepted.glob("*.npz")
                if re.fullmatch("[0-9a-f]{64}.npz", p.name) and not p.is_symlink()
            ],
            "work/accepted",
            ("--ignore-existing",),
        )
        return
    sums = LOCAL / "checkpoint.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", sums], cwd=ck, check=True)
    ssh(
        f"set -eu; umask 077; mkdir -p {dest}; cd {dest}; "
        'test -f .dual-station || test -z "$(ls -A)"; touch .dual-station; '
        "mkdir -p checkpoint work/accepted tmp cache/openpi/big_vision"
    )
    code = [
        ROOT / "dual" / name
        for name in (
            "__init__.py",
            "setup.py",
            "model.py",
            "experts.py",
            "learner.py",
            "replay.py",
            "jev.py",
            "server-requirements.txt",
        )
    ]
    for folder in ("expo_ft", "single_franka", "configs"):
        code.extend(
            p
            for p in (ROOT / "expo-ft" / folder).rglob("*")
            if p.is_file() and p.suffix in (".py", ".json") and not p.is_symlink()
        )
    send(ROOT, code + [ROOT / "scripts/dual_server.sh", LOCAL / "server.env"], ".")
    send(LOCAL, [sums], ".")
    tokens = Path(os.environ.get("OPENPI_DATA_HOME", Path.home() / ".cache/openpi"))
    send(tokens, [tokens / "big_vision/paligemma_tokenizer.model"], "cache/openpi")
    send(ck, [p for p in ck.rglob("*") if p.is_file()], "checkpoint", ("--checksum",))
    ssh(f"cd {dest}/checkpoint && sha256sum --quiet -c ../checkpoint.sha256")


if __name__ == "__main__":
    main()

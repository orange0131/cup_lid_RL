"""Number retained episodes without changing the learner's immutable file keys."""

import fcntl
import hashlib
import json
import os
import re
import tempfile

from .setup import IDENTITY, LOCAL


def episode_key(trace):
    return hashlib.sha256((IDENTITY + trace.name).encode()).hexdigest()


def accepted_files(dest):
    return [
        p
        for p in dest.glob("*.npz")
        if re.fullmatch("[0-9a-f]{64}", p.stem) and p.is_file() and not p.is_symlink()
    ]


def round_label(number):
    batch, slot = divmod(number - 1, 10)
    return f"第{number:04d}轮_第{batch + 1:03d}批第{slot + 1:02d}条"


def _number(dest, folder):
    # The lock also serializes manual reviews with the interactive reviewer.
    # A missing file never releases a number for reuse.
    index = folder / "编号.json"
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        keys = json.loads(index.read_text()) if index.exists() else []
        if (
            not isinstance(keys, list)
            or not all(
                isinstance(k, str) and re.fullmatch("[0-9a-f]{64}", k) for k in keys
            )
            or len(keys) != len(set(keys))
        ):
            raise ValueError(f"编号记录异常，未覆盖 {index}")
        files = accepted_files(dest)
        known = set(keys)
        new = [f for f in files if f.stem not in known]
        if new:
            # Previously accepted packages are ordered by their original write time.
            keys.extend(
                f.stem
                for f in sorted(new, key=lambda p: (p.stat().st_mtime_ns, p.name))
            )
            with tempfile.NamedTemporaryFile("w", dir=folder, delete=False) as tmp:
                json.dump(keys, tmp, indent=2)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, index)
        return {key: n for n, key in enumerate(keys, 1)}


def _link(alias, target):
    relative = os.path.relpath(target, alias.parent)
    try:
        alias.symlink_to(relative)
    except FileExistsError:
        if not alias.is_symlink() or os.readlink(alias) != relative:
            raise ValueError(f"同名文件已存在，未覆盖 {alias}")


def number_packages(dest, *, current=None):
    """Build readable package names. Keep aliases outside both watcher and upload roots."""
    folder = dest.parent / "按轮次"
    raw, train = folder / "采集包", folder / "训练包"
    for directory in (raw, train):
        directory.mkdir(parents=True, exist_ok=True)
    numbers = _number(dest, folder)
    if current is None:
        episodes = {
            episode_key(trace): trace.parents[1]
            for trace in (dest.parent / "episodes").glob("*/*/logs/rtc-*")
            if trace.is_dir()
        }
    else:
        file, path = current
        episodes = {file.stem: path}
    names = {}
    for key, path in episodes.items():
        file = dest / (key + ".npz")
        if key not in numbers or not file.is_file() or file.is_symlink():
            continue
        meta = json.loads((path / "model_metadata.json").read_text())
        if meta["dual_policy"] == "base":
            policy = "原版14999"
        elif type(meta.get("expo_version")) is int:
            policy = f"EXPO-{meta['expo_version']}"
        else:
            policy = "RL-" + str(meta["dual_policy"])[:10].replace("/", "_")
        label = f"{round_label(numbers[key])}_{path.parent.name}_{path.name}_{policy}"
        _link(raw / label, path)
        _link(train / (label + ".npz"), file)
        names[key] = label
    return names


def report_packages(dest):
    names = number_packages(dest)
    print(f"已生成 {len(names)} 组轮次包名，目录 {dest.parent / '按轮次'}")
    if len(names) != len(accepted_files(dest)):
        print("部分入库文件找不到原始采集目录，已保留其编号。")


if __name__ == "__main__":
    report_packages(LOCAL / "accepted_lid")

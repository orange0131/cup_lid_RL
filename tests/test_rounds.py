"""Round naming must not change the dataset or the identity of earlier rounds."""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from dual.rounds import accepted_files, episode_key, number_packages, round_label


def sample(dest, n, *, version=None):
    raw = (
        dest.parent
        / "episodes"
        / "2026-12-24"
        / f"10.{n:02d}_盖盖子摇茶 Subtask_step-14999"
    )
    trace = raw / "logs" / f"rtc-{n}"
    trace.mkdir(parents=True)
    metadata = {
        "dual_policy": "base" if version is None else "a" * 64,
        "expo_version": version,
    }
    (raw / "model_metadata.json").write_text(json.dumps(metadata))
    file = dest / f"{episode_key(trace)}.npz"
    file.write_bytes(b"untouched")
    os.utime(file, (n, n))
    return file, raw


def test_numbered_views(tmp_path):
    dest = tmp_path / "accepted_lid"
    dest.mkdir()
    f2, raw2 = sample(dest, 2, version=50)
    f1, raw1 = sample(dest, 1)
    (dest / "incomplete.npz").touch()
    (dest / ("b" * 64 + ".npz")).symlink_to(f2)
    root = tmp_path / "按轮次"
    labels = number_packages(dest)
    assert len(labels) == 2
    assert labels[f1.stem].startswith("第0001轮_第001批第01条_2026-12-24_10.01")
    assert labels[f1.stem].endswith("原版14999")
    assert labels[f2.stem].endswith("EXPO-50")
    assert (root / "采集包" / labels[f1.stem]).resolve() == raw1
    assert (root / "采集包" / labels[f2.stem]).resolve() == raw2
    link = root / "训练包" / (labels[f2.stem] + ".npz")
    assert link.is_symlink() and link.resolve() == f2
    assert set(accepted_files(dest)) == {f1, f2}
    f1.touch()
    assert number_packages(dest) == labels
    f1.unlink()
    f3, raw3 = sample(dest, 3)
    assert number_packages(dest, current=(f3, raw3))[f3.stem].startswith("第0003轮_")
    link.unlink()
    link.write_text("existing")
    with pytest.raises(ValueError, match="未覆盖"):
        number_packages(dest)
    assert link.read_text() == "existing" and f2.read_bytes() == b"untouched"


def test_numbering_concurrent(tmp_path):
    dest = tmp_path / "accepted_lid"
    dest.mkdir()
    packages = [sample(dest, n) for n in range(1, 13)]
    with ThreadPoolExecutor(max_workers=4) as threads:
        list(threads.map(lambda pair: number_packages(dest, current=pair), packages))
    names = number_packages(dest)
    assert len(names) == 12
    assert names[packages[9][0].stem].startswith("第0010轮_第001批第10条_")
    assert names[packages[10][0].stem].startswith("第0011轮_第002批第01条_")
    assert round_label(52) == "第0052轮_第006批第02条"

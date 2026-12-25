"""One reviewed, closed 30 Hz RTC log per immutable replay object."""

import argparse
import json
import sys
from pathlib import Path
import tempfile
import time

import numpy as np
from .setup import IDENTITY, LOCAL
from .rounds import accepted_files, episode_key, number_packages, report_packages

PROMPTS = (
    "Put on the lids and press them firmly into place",
    "Shake the tea",
    "Set down the cup and return both hands to their starting positions",
)
SOURCES = ("policy", "human", "hold", "resume", "end")
REWARD_VERSION = "yaocha-lid-v2"
REWARDS = {
    "success": 1.0,
    "large_only": 0.25,
    "failure": -0.25,
    "drop": -0.65,
    "spill": -1.0,
}


def read(path):
    return json.loads(path.read_text())


def lid_length(stages):
    stages = np.asarray(stages)
    if stages.ndim != 1 or not len(stages) or stages[0] != 0:
        raise ValueError("回合必须从盖盖子阶段开始")
    changes = np.flatnonzero(stages != 0)
    return int(changes[0]) if len(changes) else len(stages)


def require_lid(data):
    x = data["x"]
    if x.ndim != 2 or x.shape[1] != 61 or not len(x) or not np.all(x[:, 58:] == [1, 0, 0]):
        raise ValueError("Only lid-stage observations are allowed")


def frames(rows):
    x, u, modes, stamps = [], [], [], []
    for row in rows:
        if row["event"] != "frame":
            continue
        stage = PROMPTS.index(row["prompt"])
        if stage != 0:
            if not x:
                raise ValueError("回合必须从盖盖子阶段开始")
            break
        mode = SOURCES.index(row["source"])
        x.append([*row["measured"], *np.eye(3)[stage]])
        u.append(row["command"])
        modes.append(mode)
        stamps.append(row["target_ros_stamp_ns"])
    return dict(
        x=np.asarray(x, np.float32),
        u=np.asarray(u, np.float32),
        source=np.asarray(modes, np.uint8),
        stamp=np.asarray(stamps, np.int64),
    )


def validate(data):
    require_lid(data)
    n = len(data["x"])
    if not (
        2 <= n <= 3700
        and data["x"].shape == (n, 61)
        and data["u"].shape == (n, 58)
        and data["source"].shape == data["stamp"].shape == (n,)
        and np.isfinite(data["x"]).all()
        and np.isfinite(data["u"]).all()
        and np.isin(data["source"], np.arange(len(SOURCES))).all()
        and (np.diff(data["stamp"]) > 0).all()
        and data["stamp"][0] > 0
        and np.isin(data["source"], [0, 1]).any()
    ):
        raise ValueError("Invalid execution log")


def validated_episode(path):
    status = read(path / "ui_status.json")
    reports = list((path / "logs").glob("shutdown-*.json"))
    (trace,) = (path / "logs").glob("rtc-*")
    run = read(trace / "run.json")
    meta = read(path / "model_metadata.json")
    if not (
        status["phase"] == "finished"
        and not status["running"]
        and run["status"] == "COMPLETE"
        and run["completion"]
        in ("pedal_b", "pedal_home", "timeout_120s", "commands_sent")
        and (run["completion"] != "pedal_home" or run.get("home_completed") is True)
        and read(path / "recording.json")["status"] == "COMPLETE"
        and reports
        and all(disabled(read(p)) for p in reports)
        and meta["train_rtc"]["record_sha256"] == IDENTITY
        and meta["dual_policy"]
    ):
        raise ValueError("Episode incomplete, unconfirmed shutdown or wrong policy")
    return trace, meta


def disabled(report):
    return report.get("status") == "PASS" and all(
        report.get("hands", {}).get(side, {}).get("confirmed_disabled") is True
        and report["hands"][side].get("last_enabled") is False
        for side in ("left", "right")
    )


def choose_retention(path):
    from .jev import choose
    from .retention import cleanup_discarded

    validated_episode(path)
    decision = path / "review_choice.json"
    if not decision.exists():
        choice = choose(
            "本回合已结束，双手失能已确认。  1 保留并核验   2 丢弃（视频导出校验后删除原始录制，保留视频和日志） > ", {"1", "2"}
        )
        value = {
            "decision": "keep" if choice == "1" else "discard",
            "cleanup_raw": choice == "2",
            "time_ns": time.time_ns(),
        }
        with tempfile.NamedTemporaryFile(mode="w", dir=path) as tmp:
            json.dump(value, tmp)
            tmp.flush()
            decision.hardlink_to(tmp.name)
    result = read(decision)["decision"]
    if result == "discard":
        cleanup_discarded(path)
    return result == "keep"


def review(path, outcome, dest):
    if outcome == "discard":
        return None
    if outcome not in REWARDS and outcome != "jev":
        raise ValueError("Invalid outcome")
    choice = path / "review_choice.json"
    if choice.exists() and read(choice).get("decision") != "keep":
        return None
    trace, meta = validated_episode(path)
    episode = episode_key(trace)
    file = dest / (episode + ".npz")
    if file.exists():
        raise FileExistsError(file)
    with (trace / "control.jsonl").open() as f:
        data = frames(map(json.loads, f))
    validate(data)
    from .images import pack

    assisted = np.isin(data["source"], [1, 2, 3]).any()
    data.update(pack(path, data["stamp"]))
    if np.count_nonzero(data["source"][data["rgb_indices"]] <= 1) <= 8:
        raise ValueError("Insufficient aligned transitions")
    evidence = {}
    if outcome == "jev":
        from .jev import human_review

        outcome, evidence = human_review(data)
        if outcome is None:
            return None
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest) as tmp:
        np.savez_compressed(
            tmp,
            **data,
            assisted=assisted,
            reward=REWARDS[outcome],
            reward_version=REWARD_VERSION,
            outcome=outcome,
            jev=json.dumps(evidence, ensure_ascii=False, sort_keys=True),
            identity=IDENTITY,
            policy=meta["dual_policy"],
            episode=episode,
        )
        tmp.flush()
        file.hardlink_to(tmp.name)
    try:
        label = number_packages(dest, current=(file, path))[episode]
        print(f"已入库 {label}.npz", flush=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"已入库 {file.name}，编号失败，可运行 bash scripts/dual.sh rounds 补齐。{error}", file=sys.stderr)
    return file


def transitions(file):
    import cv2
    from .model import FIELDS

    with np.load(file, allow_pickle=False) as archive:
        d = dict(archive)
    validate(d)
    ids = d["rgb_indices"]
    stamps = d["stamp"]
    offsets = d["offsets"]
    assisted = bool(np.isin(d["source"], [1, 2, 3]).any())
    reward = d["reward"].item()
    if (
        "reward_version" not in d
        or "outcome" not in d
        or d["reward_version"].item() != REWARD_VERSION
        or REWARDS.get(d["outcome"].item()) != reward
    ):
        raise ValueError("Inconsistent lid episode outcome and reward")
    if not (
        d["identity"].item() == IDENTITY
        and d["episode"].item() == file.stem
        and assisted == bool(d["assisted"])
        and len(ids) > 8
        and np.array_equal(ids, np.arange(ids[0], len(stamps)))
        and ids[0] >= 0
        and d["rgb_ns"].shape == (len(ids), 3)
        and offsets.shape == (3 * len(ids) + 1,)
        and offsets[0] == 0
        and offsets[-1] == len(d["jpeg"])
        and (np.diff(offsets) > 0).all()
    ):
        raise ValueError("Invalid reviewed EXPO replay")
    ages = stamps[ids, None] - d["rgb_ns"]
    if ages.min() < 0 or ages.max() > 200_000_000:
        raise ValueError("Invalid RGB time alignment")
    valid = np.flatnonzero(d["source"][ids] <= 1)
    if len(valid) <= 8:
        raise ValueError("Short replay")
    success = reward == REWARDS["success"]
    for row in valid:
        i = ids[row]
        obs = {"observation/state": d["x"][i, :58], "prompt": PROMPTS[0]}
        for j, key in enumerate(FIELDS):
            lo, hi = offsets[row * 3 + j : row * 3 + j + 2]
            bgr = cv2.imdecode(d["jpeg"][lo:hi], cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != (224, 224, 3):
                raise ValueError("Invalid camera frame")
            obs[key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        done = row == valid[-1]
        yield dict(
            observations=obs,
            actions=d["u"][i],
            rewards=float(reward) if done else 0.0,
            masks=float(not done),
            dones=done,
            is_hil=bool(d["source"][i] == 1),
            is_success=success,
            episode_success=success,
            episode_human_assisted=assisted,
            vla_eligible=success and not assisted,
        )


def collection_progress(dest):
    count = len(accepted_files(dest))
    batches, pending = divmod(count, 10)
    return f"本机已保留 {count} 轮，已凑齐 {batches} 批，下一批 {pending}/10 轮。"


def finished_episodes(root, started_ns, handled):
    for status in sorted(root.glob("*/*/ui_status.json")):
        path = status.parent
        if path in handled or not status.resolve().is_relative_to(root.resolve()):
            continue
        try:
            if status.stat().st_mtime_ns < started_ns:
                continue
            state = read(status)
        except (OSError, json.JSONDecodeError):
            continue
        if state.get("phase") == "finished" and state.get("running") is False:
            handled.add(path)
            yield path


def watch(dest):
    import fcntl

    root = LOCAL / "episodes"
    root.mkdir(exist_ok=True)
    if not sys.stdin.isatty():
        raise SystemExit("连续核验需要交互终端。")
    with (LOCAL / "review.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("已有连续核验窗口在运行。") from None
        started = time.time_ns()
        try:
            report_packages(dest)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"历史包编号失败，原始数据未改动。{error}", file=sys.stderr)
        handled = set()
        print(
            f"等待新完成的回合 {root}。先选 1 保留或 2 丢弃，保留后再进行 JEV 核验，按 Ctrl+C 退出。",
            flush=True,
        )
        while True:
            for path in finished_episodes(root, started, handled):
                print(f"\n仅核验盖盖子阶段 {path}", flush=True)
                try:
                    if not choose_retention(path):
                        print("本回合已丢弃，保留视频和日志，不发送 JEV、不入库、不计数。", flush=True)
                        print(collection_progress(dest), flush=True)
                        continue
                    file = review(path, "jev", dest)
                except FileExistsError:
                    print("该回合已入库，跳过。")
                    continue
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    KeyError,
                    TypeError,
                    ImportError,
                ) as error:
                    print(f"本轮未入库，请检查录制和失能报告。{error}", file=sys.stderr)
                    continue
                if not file:
                    print("已跳过，本轮不计数。")
                print(collection_progress(dest), flush=True)
            time.sleep(2)


if __name__ == "__main__":
    dest = LOCAL / "accepted_lid"
    if sys.argv[1:] == ["--watch"]:
        try:
            watch(dest)
        except KeyboardInterrupt:
            print("\n连续核验已退出。")
        sys.exit(0)
    p = argparse.ArgumentParser()
    p.add_argument("episode", type=Path)
    p.add_argument("decision", choices=[*REWARDS, "discard", "jev"])
    args = p.parse_args()
    if not review(args.episode, args.decision, dest):
        print("未入库，本轮不计数")
    print(collection_progress(dest), file=sys.stderr)

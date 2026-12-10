#!/usr/bin/env python3
"""One-shot joint trace; record with deploy_lemon_pi05.py --trace-dir DIR."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_follow_policy import metrics, positions, sample

SIDES = ("left", "right")


class JointTrace:
    def __init__(self, root, arms, settings, metadata):
        requested_root = Path(root).expanduser().resolve()
        # Keep every run and make retries safe when a timestamped directory already exists.
        self.root = requested_root
        suffix = 0
        while True:
            try:
                self.root.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                suffix += 1
                self.root = requested_root.with_name(f"{requested_root.name}_{suffix:02d}")
        self.arms = arms
        self.lock = threading.Lock()
        self.active = True
        self.subscriptions = []
        self.started = time.monotonic()
        self.last_flush = self.started
        self.errors = {}
        self.files = [(self.root / name).open("w", newline="", encoding="utf-8")
                      for name in ("commands.csv", "feedback.csv")]
        self.commands, self.feedback = [csv.writer(stream) for stream in self.files]
        self.commands.writerow(["time_s", "side", "action_index", "inference_s", "duration_s",
                                *[f"raw_j{i}_deg" for i in range(6)],
                                *[f"target_j{i}_deg" for i in range(6)]])
        self.feedback.writerow(["time_s", "side", "header_stamp_ns",
                                *[f"j{i}_deg" for i in range(6)]])
        (self.root / "metadata.json").write_text(json.dumps({
            "settings": settings, "policy": metadata,
            "joint_names": {side: list(arm.joint_names) for side, arm in arms.items()},
            "units": "degrees",
            "time_basis": "host monotonic seconds since trace start; feedback arrival time",
        }, indent=2) + "\n", encoding="utf-8")

    def start(self):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        for side, arm in self.arms.items():
            subscription = arm.node.create_subscription(
                JointState, arm.config.joint_state_topic,
                lambda msg, side=side: self.receive(side, msg), qos_profile_sensor_data)
            self.subscriptions.append((arm.node, subscription))

    def receive(self, side, message):
        timestamp = time.monotonic() - self.started
        try:
            values = positions(message, self.arms[side].joint_names)
        except (ValueError, IndexError) as exc:
            with self.lock:
                self.errors[side] = str(exc)
            return
        stamp = message.header.stamp
        with self.lock:
            if self.active:
                self.feedback.writerow([timestamp, side, stamp.sec * 1_000_000_000 + stamp.nanosec,
                                        *values])

    def command(self, side, timestamp, raw_rad, target_deg, action_index, inference_s, duration_s):
        raw = np.degrees(np.asarray(raw_rad, dtype=float))
        target = np.asarray(target_deg, dtype=float)
        if raw.shape != (6,) or target.shape != (6,) or not np.isfinite([raw, target]).all():
            raise ValueError("关节记录必须是 6 个有限角度")
        with self.lock:
            if self.active:
                self.commands.writerow([timestamp - self.started, side, action_index,
                                        inference_s, duration_s, *raw, *target])
                if timestamp - self.last_flush >= 1:
                    for stream in self.files:
                        stream.flush()
                    self.last_flush = timestamp

    def stop(self):
        with self.lock:
            self.active = False
            for stream in self.files:
                stream.close()
        for node, subscription in self.subscriptions:
            node.destroy_subscription(subscription)
        self.subscriptions.clear()

    def report(self, failure=None):
        plot_trace(self.root, failure=failure, feedback_errors=self.errors)


def plot_trace(root, *, failure=None, feedback_errors=None):
    """Compare at actual feedback arrival times, without shifting away response delay."""
    root = Path(root)
    with (root / "commands.csv").open() as stream:
        commands = list(csv.DictReader(stream))
    with (root / "feedback.csv").open() as stream:
        feedback = list(csv.DictReader(stream))
    metadata = json.loads((root / "metadata.json").read_text())
    summary = {"failure": failure, "feedback_errors": feedback_errors or {}, "arms": {},
               "metric_meaning": "same-time angle difference; includes normal controller delay",
               "units": "degrees", "time_basis": metadata["time_basis"]}
    if not commands:
        summary["status"] = "No policy commands sent; tracking was not tested."
        (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"未发送模型动作；已保存空记录：{root}", flush=True)
        return summary

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    origin = min(float(row["time_s"]) for row in commands)
    for side in SIDES:
        cmd = [row for row in commands if row["side"] == side]
        fb = sorted((row for row in feedback if row["side"] == side),
                    key=lambda row: float(row["time_s"]))
        if not cmd:
            summary["arms"][side] = {"status": "No commands sent."}
            continue
        ct = np.array([float(row["time_s"]) for row in cmd])
        raw = np.array([[float(row[f"raw_j{i}_deg"]) for i in range(6)] for row in cmd])
        target = np.array([[float(row[f"target_j{i}_deg"]) for i in range(6)] for row in cmd])
        end = ct[-1] + float(cmd[-1]["duration_s"])
        fb = [row for row in fb if ct[0] <= float(row["time_s"]) <= end]
        ft = np.array([float(row["time_s"]) for row in fb])
        actual = np.array([[float(row[f"j{i}_deg"]) for i in range(6)] for row in fb])
        result = {"commands": len(cmd), "feedback_samples": len(fb),
                  "clipped_commands": int(np.sum(np.any(np.abs(raw - target) > 1e-6, axis=1)))}
        if len(fb):
            # Targets persist until replaced; never interpolate between two commands.
            result["sent_vs_feedback"] = metrics(sample(ct, target, ft, hold=True) - actual)
            result["model_vs_feedback"] = metrics(sample(ct, raw, ft, hold=True) - actual)
            result["largest_feedback_gap_s"] = float(np.max(np.diff(ft))) if len(ft) > 1 else None
        else:
            result["status"] = "No feedback after commands; tracking could not be measured."
        summary["arms"][side] = result
        fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
        for joint, axis in enumerate(axes.flat):
            # Extend the held last target only through the recorded feedback window.
            tail = max(ct[-1], ft[-1]) if len(ft) else ct[-1]
            times = np.append(ct, tail) - origin
            axis.step(times, np.append(raw[:, joint], raw[-1, joint]), where="post",
                      color="tab:orange", ls="--", lw=1, label="Model output")
            axis.step(times, np.append(target[:, joint], target[-1, joint]), where="post",
                      color="tab:blue", lw=1, label="Sent target (limited)")
            if len(ft):
                axis.plot(ft - origin, actual[:, joint], color="black", lw=.9, label="UR feedback")
            axis.set_title(f"J{joint + 1}: {metadata['joint_names'][side][joint]}")
            axis.set_ylabel("Angle (deg)")
            axis.grid(alpha=.3)
        axes[0, 0].legend()
        for axis in axes[-1]:
            axis.set_xlabel("Time since first model command (s)")
        fig.suptitle(f"{side.upper()} arm: model output / sent target / actual feedback")
        fig.tight_layout()
        fig.savefig(root / f"{side}_joints.png", dpi=150)
        plt.close(fig)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"关节曲线、CSV、误差汇总已保存：{root}", flush=True)
    return summary


def self_check():
    """Synthetic clipping, shuffled joint names, causal time alignment and plotting."""
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    names = [f"joint{i}" for i in range(6)]
    with TemporaryDirectory() as tmp:
        trace = JointTrace(Path(tmp) / "trace", {s: SimpleNamespace(joint_names=names) for s in SIDES},
                           {}, {"checkpoint": "synthetic"})
        for side in SIDES:
            trace.command(side, trace.started + 1, np.radians([10] * 6), [2] * 6, 7, .1, .15)
            trace.command(side, trace.started + 1.1, np.radians([20] * 6), [4] * 6, 8, .1, .15)
        # A pre-command sample must be excluded. Delayed feedback follows the sent target.
        with trace.lock:
            for side in SIDES:
                for timestamp, angle in ((.5, 100), (1.05, 1), (1.15, 3), (1.2, 4)):
                    trace.feedback.writerow([timestamp, side, 0, *([angle] * 6)])
        shuffled = SimpleNamespace(name=names[::-1], position=np.radians(range(5, -1, -1)))
        assert np.allclose(positions(shuffled, names), range(6))
        trace.stop()
        result = plot_trace(trace.root)
        for side in SIDES:
            stats = result["arms"][side]
            assert stats["clipped_commands"] == 2 and stats["feedback_samples"] == 3
            assert np.isclose(stats["sent_vs_feedback"]["rmse_deg"], np.sqrt(2 / 3))
            assert stats["model_vs_feedback"]["rmse_deg"] > 10
            assert (trace.root / f"{side}_joints.png").stat().st_size > 1000
    print("Joint trace self-check passed; no hardware connected.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path, nargs="?", help="重新绘制已保存的 CSV")
    parser.add_argument("--self-check", action="store_true", help="合成数据检查，不连接硬件")
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.trace_dir:
        root = args.trace_dir.expanduser().resolve()
        previous = root / "summary.json"
        saved = json.loads(previous.read_text()) if previous.exists() else {}
        plot_trace(root, failure=saved.get("failure"), feedback_errors=saved.get("feedback_errors"))
    else:
        parser.error("用 deploy_lemon_pi05.py --execute --trace-dir DIR 录制；传入 DIR 可重新绘图")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""通过官方 UR ROS 2 Driver 只读记录关节角和常用状态到 CSV。

示例：
    python tools/record_arm_joints.py --output records/arm.csv --duration 30 --hz 20
    python tools/record_arm_joints.py --output records/arm_deg.csv --unit deg

记录列包含时间戳、6 个关节角、模式、安全模式、静止状态和安全限位状态。
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from robot_control.arm.ur_adapter import UrArmAdapter
from robot_control.config import load_config


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="只读记录 UR 关节角")
    result.add_argument("--config", default=str(PROJECT_ROOT / "robot_control/config/ur_right_hand.yaml"))
    result.add_argument("--pair", default="ur_right_hand")
    result.add_argument("--output", required=True, help="输出 CSV 路径")
    result.add_argument("--hz", type=float, default=20.0)
    result.add_argument("--duration", type=float, default=None, help="记录秒数；不填则按 Ctrl+C 停止")
    result.add_argument("--unit", choices=("deg", "rad"), default="deg")
    result.add_argument("--precision", type=int, default=2, help="保存小数位数，默认 2")
    return result


def main() -> int:
    args = parser().parse_args()
    if not math.isfinite(args.hz) or args.hz <= 0:
        raise ValueError("--hz 必须为正数")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        raise ValueError("--duration 必须为正数")
    if args.precision < 0 or args.precision > 15:
        raise ValueError("--precision 必须在 0~15")
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "timestamp_utc", "elapsed_s", "joint_1", "joint_2", "joint_3",
        "joint_4", "joint_5", "joint_6", "unit", "robot_mode",
        "safety_mode", "steady", "within_safety_limits",
    ]
    interval = 1.0 / args.hz
    start = time.monotonic()
    samples = 0
    arm_config = load_config(args.config).pair(args.pair).arm
    robot = UrArmAdapter(arm_config)
    robot.connect()
    try:
        stream = output.open("w", newline="", encoding="utf-8")
        with stream:
            writer = csv.DictWriter(stream, fieldnames=headers)
            writer.writeheader()
            print(f"开始记录: {output}")
            try:
                next_sample = time.monotonic()
                while args.duration is None or time.monotonic() - start < args.duration:
                    now = time.monotonic()
                    if now < next_sample:
                        time.sleep(next_sample - now)
                    snapshot = robot.status(
                        "记录 UR 关节状态", dashboard_cache_seconds=1.0
                    )
                    joints = [float(value) for value in snapshot["joint_positions"]]
                    if len(joints) != 6 or not all(math.isfinite(value) for value in joints):
                        raise RuntimeError("收到的关节反馈不是 6 个有限数值")
                    if args.unit == "rad":
                        joints = [math.radians(value) for value in joints]
                    elapsed = time.monotonic() - start
                    writer.writerow({
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "elapsed_s": f"{elapsed:.6f}",
                        **{f"joint_{i + 1}": f"{value:.{args.precision}f}" for i, value in enumerate(joints)},
                        "unit": args.unit,
                        "robot_mode": str(snapshot["mode"]),
                        "safety_mode": str(snapshot["safety"]),
                        "steady": str(snapshot["steady"]),
                        "within_safety_limits": str(snapshot["limits"]),
                    })
                    stream.flush()
                    samples += 1
                    next_sample += interval
                    if next_sample < time.monotonic():
                        next_sample = time.monotonic()
            except KeyboardInterrupt:
                print("\n收到 Ctrl+C，停止记录。")
    finally:
        robot.close()
    print(f"记录完成：{samples} 个采样，文件：{output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"记录失败：{exc}", file=sys.stderr)
        raise SystemExit(1)

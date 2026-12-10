#!/usr/bin/env python3
"""通过官方 UR ROS 2 Driver 只读获取当前 6 个关节角。

示例：
    python tools/get_arm_joints.py --unit deg
    python tools/get_arm_joints.py --watch --hz 10 --unit deg

本工具只读取 ROS 2 关节状态和 Dashboard 状态，不会上电、不运动、不下电。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from robot_control.arm.ur_adapter import UrArmAdapter
from robot_control.config import load_config


def format_values(values: Sequence[float], unit: str) -> list[float]:
    result = [float(value) for value in values]
    if len(result) != 6:
        raise RuntimeError(f"期望 6 个关节角，实际收到 {len(result)} 个")
    if not all(math.isfinite(value) for value in result):
        raise RuntimeError("关节反馈包含非有限数值")
    if unit == "rad":
        return [math.radians(value) for value in result]
    return result


def read_once(robot: UrArmAdapter, unit: str, precision: int) -> None:
    snapshot = robot.status("只读关节状态", dashboard_cache_seconds=1.0)
    values = format_values(snapshot["joint_positions"], unit)
    label = "rad" if unit == "rad" else "deg"
    text = ", ".join(f"{value:.{precision}f}" for value in values)
    print(f"关节角({label}): [{text}]")
    print(
        "状态: "
        f"mode={snapshot['mode']}, "
        f"safety={snapshot['safety']}, "
        f"steady={snapshot['steady']}, "
        f"within_configured_limits={snapshot['limits']}",
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="只读获取 UR 当前关节角")
    result.add_argument("--config", default=str(PROJECT_ROOT / "robot_control/config/ur_right_hand.yaml"))
    result.add_argument("--pair", default="ur_right_hand")
    result.add_argument("--unit", choices=("deg", "rad"), default="deg")
    result.add_argument("--precision", type=int, default=2, help="显示小数位数，默认 2")
    result.add_argument("--watch", action="store_true", help="持续读取")
    result.add_argument("--hz", type=float, default=10.0, help="持续读取频率")
    return result


def main() -> int:
    args = parser().parse_args()
    if args.precision < 0 or args.precision > 12:
        raise ValueError("--precision 必须在 0~12")
    if args.watch and (not math.isfinite(args.hz) or args.hz <= 0):
        raise ValueError("--hz 必须为正数")

    arm_config = load_config(args.config).pair(args.pair).arm
    robot = UrArmAdapter(arm_config)
    robot.connect()
    try:
        if not args.watch:
            read_once(robot, args.unit, args.precision)
            return 0
        interval = 1.0 / args.hz
        print("开始持续读取，按 Ctrl+C 停止。")
        while True:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]", end=" ")
            read_once(robot, args.unit, args.precision)
            time.sleep(interval)
    finally:
        robot.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已停止读取。")
        raise SystemExit(130)
    except Exception as exc:
        print(f"读取失败：{exc}", file=sys.stderr)
        raise SystemExit(1)

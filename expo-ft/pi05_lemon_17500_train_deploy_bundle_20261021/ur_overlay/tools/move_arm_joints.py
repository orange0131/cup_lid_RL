#!/usr/bin/env python3
"""按程序内给定的角度值执行一次 UR FollowJointTrajectory。

修改 ``TARGET_JOINTS_DEG`` 即可改变目标关节角，顺序为 1~6 号关节，单位为度。
默认只校验目标并连接读取状态；必须显式添加 ``--execute`` 才会发送运动指令。
程序不会自动上电或下电，运动前要求机械臂已经处于 Running、上电、静止且安全限位内。
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from robot_control.arm.ur_adapter import UrArmAdapter
from robot_control.config import load_config


# 目标关节角，单位：deg。按 1~6 号关节顺序填写，必须正好 6 个值。
# 必须先用 get_arm_joints.py 读取本机 UR 姿态，再填写经现场确认安全的目标。
TARGET_JOINTS_DEG: list[float] = []

def validate_target(values: list[float]) -> list[float]:
    if len(values) != 6:
        raise ValueError("TARGET_JOINTS_DEG 必须包含 6 个关节角")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("TARGET_JOINTS_DEG 必须全部为有限数值")
    return values


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="按程序内给定角度执行 UR 关节轨迹")
    result.add_argument("--config", default=str(PROJECT_ROOT / "robot_control/config/ur_right_hand.yaml"))
    result.add_argument("--pair", default="ur_right_hand")
    result.add_argument("--acceleration", type=float, default=20.0, help="预留加速度，单位 deg/s²")
    result.add_argument("--velocity", type=float, default=10.0, help="最大平均速度，单位 deg/s")
    result.add_argument("--timeout", type=float, default=60.0, help="等待反馈稳定的最长时间，单位秒")
    result.add_argument("--settle-time", type=float, default=0.5, help="反馈连续稳定时间，单位秒")
    result.add_argument("--stability-delta", type=float, default=0.1, help="相邻反馈最大变化量，单位 deg")
    result.add_argument("--start-delay", type=float, default=0.2, help="action 完成后的等待时间，单位秒")
    result.add_argument("--execute", action="store_true", help="实际发送运动指令")
    return result


def main() -> int:
    args = parser().parse_args()
    if args.acceleration <= 0 or args.velocity <= 0:
        raise ValueError("--acceleration 和 --velocity 必须为正数")
    if args.timeout <= 0 or args.settle_time <= 0 or args.stability_delta < 0 or args.start_delay < 0:
        raise ValueError("等待参数不合法：timeout/settle-time 必须大于 0，stability-delta/start-delay 不能为负数")
    target = validate_target([float(value) for value in TARGET_JOINTS_DEG])
    print(f"目标关节角(deg): {[round(value, 2) for value in target]}")

    arm = UrArmAdapter(load_config(args.config).pair(args.pair).arm)
    try:
        arm.connect()
        current = arm.check_motion_ready("MoveJ")
        print(f"当前状态: mode={current['mode']}, power={current['power']}, steady={current['steady']}, limits={current['limits']}")
        print(f"当前关节角(deg): {[round(value, 2) for value in current['joint_positions']]}")
        if not args.execute:
            print("当前为检查模式；确认安全后使用 --execute 才会运动。")
            return 0
        arm.move_joint(
            target,
            acceleration=args.acceleration,
            velocity=args.velocity,
            wait=True,
            timeout=args.timeout,
            settle_time=args.settle_time,
            stability_delta=args.stability_delta,
            start_delay=args.start_delay,
        )
        print("UR 运动完成；External Control 程序保持运行，机械臂保持上电。")
        return 0
    finally:
        arm.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止执行。", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"运动失败：{exc}", file=sys.stderr)
        raise SystemExit(1)

#!/usr/bin/env python3
"""将 UR5e 和右手移动到程序内定义的初始位置。

默认只校验配置；必须显式添加 ``--execute`` 才会执行复位。
运行前必须启动 UR 与 O30 ROS2 驱动，并清空机械臂和灵巧手活动范围。
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from robot_control.config import load_config
from robot_control.system import RobotSystem


# ---------------------------------------------------------------------------
# 在这里填写初始位置
# ---------------------------------------------------------------------------

# 机械臂 1~6 号关节的初始角度，单位：deg。
# AUBO 的初始角不能沿用到 UR。先读取并确认 UR 安全姿态，再填入 6 个值。
ARM_HOME_JOINTS_DEG: list[float] = []

# O30 右手 20 个关节的初始位置，取值范围：0~255。
HAND_HOME_POSITIONS = [
    33, 23, 96, 176, 212, 162, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
]

# 默认先复位手，避免手中物体或弯曲手指影响机械臂返回。
# 如现场路径要求相反，可改为 ("arm", "hand")。
RETURN_ORDER = ("hand", "arm")

# 复位完成后是否自动给机械臂下电。
POWER_OFF_AFTER_RETURN = False
STOP_PROGRAM_AFTER_RETURN = False
AUTO_POWER_ON = False


# ---------------------------------------------------------------------------
# 设备和运动参数
# ---------------------------------------------------------------------------

CONFIG_PATH = PROJECT_ROOT / "robot_control/config/ur_right_hand.yaml"
PAIR_NAME = "ur_right_hand"

CONNECT_TIMEOUT = 10.0
POWER_ON_TIMEOUT = 30.0

ARM_ACCELERATION = 20.0
ARM_VELOCITY = 10.0
ARM_TIMEOUT = 60.0
ARM_START_DELAY = 0.2
ARM_SETTLE_TIME = 0.5
ARM_STABILITY_DELTA_DEG = 0.1

HAND_TIMEOUT = 15.0
HAND_SETTLE_TIME = 0.5
HAND_STABILITY_DELTA = 1.0


def _finite_values(values: Sequence[float], count: int, name: str) -> list[float]:
    result = [float(value) for value in values]
    if len(result) != count:
        raise ValueError(f"{name} 必须包含 {count} 个值，实际为 {len(result)} 个")
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} 必须全部为有限数值")
    return result


def validate_settings() -> tuple[list[float], list[float]]:
    arm_target = _finite_values(ARM_HOME_JOINTS_DEG, 6, "ARM_HOME_JOINTS_DEG")
    hand_target = _finite_values(HAND_HOME_POSITIONS, 20, "HAND_HOME_POSITIONS")
    if any(value < 0 or value > 255 for value in hand_target):
        raise ValueError("HAND_HOME_POSITIONS 的所有值必须在 0~255 范围内")
    if tuple(RETURN_ORDER) not in (("hand", "arm"), ("arm", "hand")):
        raise ValueError('RETURN_ORDER 只能是 ("hand", "arm") 或 ("arm", "hand")')
    if ARM_ACCELERATION <= 0 or ARM_VELOCITY <= 0:
        raise ValueError("ARM_ACCELERATION 和 ARM_VELOCITY 必须大于 0")
    if min(ARM_TIMEOUT, ARM_SETTLE_TIME, HAND_TIMEOUT, HAND_SETTLE_TIME) <= 0:
        raise ValueError("运动超时和连续稳定时间必须大于 0")
    if min(ARM_START_DELAY, ARM_STABILITY_DELTA_DEG, HAND_STABILITY_DELTA) < 0:
        raise ValueError("启动延时和稳定阈值不能小于 0")
    return arm_target, hand_target


def validate_arm_limits(pair, target: Sequence[float]) -> None:
    limit = float(pair.config.arm.joint_limit_deg)
    for index, value in enumerate(target, start=1):
        if abs(value) > limit:
            raise ValueError(f"UR 关节 {index}={value:.2f} deg 超出配置限位 ±{limit:.2f} deg")


def return_hand(pair, target: Sequence[float]) -> None:
    pair.check_ready()
    print(f"[复位] 右手目标位置: {[round(value, 2) for value in target]}")
    pair.hand.move_position(
        target,
        wait=True,
        timeout=HAND_TIMEOUT,
        settle_time=HAND_SETTLE_TIME,
        stability_delta=HAND_STABILITY_DELTA,
    )


def return_arm(pair, target: Sequence[float]) -> None:
    pair.arm.check_motion_ready("机械臂回归初始位置")
    print(f"[复位] 机械臂目标角度(deg): {[round(value, 2) for value in target]}")
    pair.arm.move_joint(
        target,
        acceleration=ARM_ACCELERATION,
        velocity=ARM_VELOCITY,
        wait=True,
        timeout=ARM_TIMEOUT,
        start_delay=ARM_START_DELAY,
        settle_time=ARM_SETTLE_TIME,
        stability_delta=ARM_STABILITY_DELTA_DEG,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="UR5e 与右手回归初始位置")
    parser.add_argument("--execute", action="store_true", help="实际执行复位动作")
    args = parser.parse_args()
    arm_target, hand_target = validate_settings()
    config = load_config(CONFIG_PATH)
    pair_config = config.pair(PAIR_NAME)
    if not pair_config.enabled:
        raise RuntimeError(f"配置中的控制组 {PAIR_NAME} 未启用")
    if pair_config.hand.side != "right":
        raise RuntimeError("当前复位工具只允许控制右手")

    print("UR 与右手复位配置检查通过，请确保设备活动范围内无人和障碍物。")
    print(f"执行顺序: {' -> '.join(RETURN_ORDER)}")
    if not args.execute:
        print("当前为检查模式；确认现场安全后使用 --execute 才会运动。")
        return 0

    system = RobotSystem(config)
    pair = system.pair(PAIR_NAME)
    completed = False
    try:
        pair.connect(timeout=CONNECT_TIMEOUT)
        pair.check_ready()
        validate_arm_limits(pair, arm_target)

        if AUTO_POWER_ON:
            print("[复位] 状态检查通过，正在给 UR 上电并等待 RUNNING...")
            pair.power_on(timeout=POWER_ON_TIMEOUT)
        else:
            pair.arm.check_motion_ready("复位")

        for device in RETURN_ORDER:
            if device == "hand":
                return_hand(pair, hand_target)
            else:
                return_arm(pair, arm_target)

        if POWER_OFF_AFTER_RETURN:
            print("[复位] 动作完成，正在给机械臂下电...")
            pair.arm.power_off(timeout=POWER_ON_TIMEOUT)
        else:
            if STOP_PROGRAM_AFTER_RETURN:
                print("[复位] 动作完成，正在停止 UR External Control 程序...")
                pair.arm.stop_program()
            else:
                print("[复位] 动作完成，UR 保持上电，External Control 保持运行。")
        completed = True
        print("UR 与右手已回归初始位置。")
        return 0
    finally:
        system.close()
        if not completed:
            print(
                "复位未完整结束。机械臂可能仍处于上电状态，"
                "请确认 UR 静止后再执行 small_motion_power_off.py --execute。",
                file=sys.stderr,
            )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n复位被中断，请检查机械臂和灵巧手状态。", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"复位失败：{exc}", file=sys.stderr)
        raise SystemExit(1)

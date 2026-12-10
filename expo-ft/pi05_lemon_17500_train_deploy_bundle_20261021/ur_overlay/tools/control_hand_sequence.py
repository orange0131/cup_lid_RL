#!/usr/bin/env python3
"""连续执行程序内定义的 O30 右手位置序列。

直接运行本文件就会开始控制，不需要 ``--execute``。本工具只通过 ROS2
控制灵巧手，不连接机械臂。运行前必须先启动 O30 ROS2 驱动。
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from robot_control.config import load_config
from robot_control.hand.ros_hand_client import RosHandClient


# ---------------------------------------------------------------------------
# 在这里填写灵巧手连续控制点
# ---------------------------------------------------------------------------

# 每个控制点必须包含 20 个值，取值范围均为 0~255。
# 程序严格按照列表中的先后顺序执行。
HAND_SEQUENCE = [
    [0, 0, 240, 185, 142, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    # [0, 0, 240, 185, 142, 0, 0, 255, 255, 235, 202, 255, 255, 255, 255, 0, 0, 0, 0, 0],
    # [0, 118, 240, 185, 142, 0, 150, 255, 255, 235, 202, 255, 255, 255, 255, 0, 0, 0, 0, 0],
    # [0, 118, 240, 185, 142, 0, 255, 255, 255, 235, 202, 255, 255, 255, 255, 0, 0, 0, 0, 0],
    # [0, 118, 240, 185, 142, 0, 255, 255, 255, 235, 202, 255, 255, 255, 255, 85, 255, 255, 255, 255],
]

# 执行轮数。1 表示执行一轮；大于 1 表示重复指定轮数；0 表示一直循环。
REPEAT_COUNT = 1

# 每个控制点稳定后额外停留的时间，单位秒。设为 0 表示立即执行下一点。
POINT_INTERVAL_SECONDS = 0.0


# ---------------------------------------------------------------------------
# 连接和等待参数
# ---------------------------------------------------------------------------

CONFIG_PATH = PROJECT_ROOT / "robot_control/config/ur_right_hand.yaml"
PAIR_NAME = "ur_right_hand"
CONNECT_TIMEOUT = 10.0
HAND_TIMEOUT = 15.0
HAND_SETTLE_TIME = 0.5
HAND_STABILITY_DELTA = 1.0


def validate_sequence(points: Sequence[Sequence[float]]) -> list[list[float]]:
    if not points:
        raise ValueError("HAND_SEQUENCE 不能为空")
    normalized: list[list[float]] = []
    for index, point in enumerate(points, start=1):
        values = [float(value) for value in point]
        if len(values) != 20:
            raise ValueError(
                f"HAND_SEQUENCE 第 {index} 个控制点必须包含 20 个值，"
                f"实际为 {len(values)} 个"
            )
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"HAND_SEQUENCE 第 {index} 个控制点包含非有限数值")
        if any(value < 0 or value > 255 for value in values):
            raise ValueError(f"HAND_SEQUENCE 第 {index} 个控制点超出 0~255 范围")
        normalized.append(values)
    return normalized


def validate_settings() -> None:
    if not isinstance(REPEAT_COUNT, int) or REPEAT_COUNT < 0:
        raise ValueError("REPEAT_COUNT 必须是大于等于 0 的整数")
    if not math.isfinite(POINT_INTERVAL_SECONDS) or POINT_INTERVAL_SECONDS < 0:
        raise ValueError("POINT_INTERVAL_SECONDS 必须是大于等于 0 的有限数值")
    if CONNECT_TIMEOUT <= 0 or HAND_TIMEOUT <= 0 or HAND_SETTLE_TIME <= 0:
        raise ValueError("连接超时、动作超时和连续稳定时间必须大于 0")
    if HAND_STABILITY_DELTA < 0:
        raise ValueError("HAND_STABILITY_DELTA 不能小于 0")


def run_sequence(hand: RosHandClient, points: Sequence[Sequence[float]]) -> None:
    cycle = 0
    while REPEAT_COUNT == 0 or cycle < REPEAT_COUNT:
        cycle += 1
        cycle_text = str(cycle) if REPEAT_COUNT == 0 else f"{cycle}/{REPEAT_COUNT}"
        print(f"[右手连续控制] 开始第 {cycle_text} 轮")
        for index, target in enumerate(points, start=1):
            # 每个控制点发送前重新检查状态话题是否仍然在线。
            state = hand.wait_ready(timeout=CONNECT_TIMEOUT)
            print(
                f"[右手连续控制] 状态正常，执行第 {index}/{len(points)} 个控制点；"
                f"当前反馈: {[round(value, 2) for value in state.positions]}"
            )
            hand.move_position(
                target,
                wait=True,
                timeout=HAND_TIMEOUT,
                settle_time=HAND_SETTLE_TIME,
                stability_delta=HAND_STABILITY_DELTA,
            )
            if POINT_INTERVAL_SECONDS > 0:
                time.sleep(POINT_INTERVAL_SECONDS)
        print(f"[右手连续控制] 第 {cycle_text} 轮完成")


def main() -> int:
    validate_settings()
    points = validate_sequence(HAND_SEQUENCE)
    config = load_config(CONFIG_PATH)
    pair_config = config.pair(PAIR_NAME)
    if not pair_config.enabled:
        raise RuntimeError(f"配置中的控制组 {PAIR_NAME} 未启用")
    if pair_config.hand.side != "right":
        raise RuntimeError("当前工具只允许控制右手")

    repeat_text = "持续循环，按 Ctrl+C 停止" if REPEAT_COUNT == 0 else f"执行 {REPEAT_COUNT} 轮"
    print(f"右手控制点数量: {len(points)}；{repeat_text}")

    hand = RosHandClient(pair_config.hand)
    try:
        hand.connect()
        initial_state = hand.wait_ready(timeout=CONNECT_TIMEOUT)
        print(
            f"已连接 {hand.state_topic}，当前反馈: "
            f"{[round(value, 2) for value in initial_state.positions]}"
        )
        run_sequence(hand, points)
        print("右手连续控制完成。")
        return 0
    finally:
        hand.disconnect()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已停止右手连续控制。", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"右手连续控制失败：{exc}", file=sys.stderr)
        raise SystemExit(1)

"""按数值点顺序执行 UR5e 与 Linker Hand 任务。

每个点只依据长度判断设备：6 个数是机械臂关节角(deg)，20 个数是 O30
灵巧手位置(0~255)。点之间严格串行执行。
"""

from __future__ import annotations

import math
from typing import Any, Iterable, List

from ..behavior_tree import Action, Sequence


def build_ur_right_hand_plan(
    pair: Any,
    plan_config: dict[str, Any] | None = None,
    *,
    arm_only: bool = False,
):
    cfg = dict(plan_config or {})
    points = cfg.get("points")
    auto_power_on = bool(cfg.get("auto_power_on", False))
    power_off = bool(cfg.get("power_off", False))
    stop_program_after_plan = bool(cfg.get("stop_program_after_plan", False))
    acceleration = float(cfg.get("acceleration_deg_s2", 20.0))
    velocity = float(cfg.get("velocity_deg_s", 10.0))
    hand_timeout = float(cfg.get("hand_timeout", 15.0))
    hand_settle_time = float(cfg.get("hand_settle_time", 0.5))
    hand_stability_delta = float(cfg.get("hand_stability_delta", 1.0))
    arm_timeout = float(cfg.get("arm_timeout", 60.0))
    arm_settle_time = float(cfg.get("arm_settle_time", 0.5))
    arm_stability_delta = float(cfg.get("arm_stability_delta_deg", 0.1))
    arm_start_delay = float(cfg.get("arm_start_delay", 1.0))
    if not isinstance(points, list) or not points:
        raise ValueError("plan.points 必须是非空数组")
    normalized: List[List[float]] = []
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)):
            raise ValueError(f"plan.points[{index}] 必须是数组")
        values = [float(value) for value in point]
        if len(values) not in (6, 20):
            raise ValueError(f"plan.points[{index}] 长度必须为 6(机械臂)或 20(灵巧手)，实际为 {len(values)}")
        if arm_only and len(values) != 6:
            raise ValueError(
                f"--arm-only 模式不允许手部点：plan.points[{index}] 长度为 {len(values)}"
            )
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"plan.points[{index}] 包含非有限数值")
        if len(values) == 20 and any(value < 0 or value > 255 for value in values):
            raise ValueError(f"plan.points[{index}] 是手部点，所有值必须在 0~255")
        normalized.append(values)

    def check(ctx):
        if arm_only:
            ctx.arm.status("UR 状态检查")
        else:
            ctx.check_ready()

    def prepare_arm(ctx):
        if auto_power_on:
            ctx.power_on()
        else:
            ctx.arm.check_motion_ready("执行任务")

    def point_action(values: List[float], index: int):
        def execute(ctx):
            if len(values) == 6:
                ctx.arm.move_joint(
                    values, acceleration, velocity, wait=True,
                    timeout=arm_timeout, settle_time=arm_settle_time,
                    stability_delta=arm_stability_delta, start_delay=arm_start_delay,
                )
            else:
                ctx.hand.move_position(
                    values, wait=True, timeout=hand_timeout,
                    settle_time=hand_settle_time,
                    stability_delta=hand_stability_delta,
                )
        return Action(f"执行第 {index + 1} 个控制点（{len(values)}维）", execute)

    def finish_arm_control(ctx):
        if power_off:
            ctx.arm.power_off()
        elif stop_program_after_plan:
            ctx.arm.stop_program()

    hand_label = "左手" if pair.config.hand.side == "left" else "右手"
    children = [
        Action("检查 UR 状态" if arm_only else f"检查 UR 与{hand_label}状态", check),
        Action("确认 UR 已进入 RUNNING", prepare_arm),
    ]
    children.extend(point_action(values, index) for index, values in enumerate(normalized))
    children.append(Action("结束机械臂控制", finish_arm_control))
    return Sequence("ur_right_hand_numeric_sequence", children)

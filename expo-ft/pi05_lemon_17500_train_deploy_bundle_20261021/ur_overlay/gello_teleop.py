"""Read-only GELLO input and bounded incremental joint mapping.

The Dynamixel bus code in this module never writes torque, goal position, or
configuration registers.  It is deliberately smaller than GELLO's general
driver so diagnostics cannot unexpectedly change leader-arm state.
"""

from __future__ import annotations

import glob
import math
import time
from dataclasses import dataclass
from typing import Any, Iterable, Sequence


PRESENT_POSITION_ADDRESS = 132
PRESENT_POSITION_LENGTH = 4
TORQUE_ENABLE_ADDRESS = 64
OPERATING_MODE_ADDRESS = 11
HARDWARE_ERROR_ADDRESS = 70
PRESENT_INPUT_VOLTAGE_ADDRESS = 144
PRESENT_TEMPERATURE_ADDRESS = 146
PULSES_PER_REVOLUTION = 4096.0


def discover_gello_ports() -> list[str]:
    """Return stable FTDI serial paths used by U2D2-style GELLO adapters."""
    return sorted(
        glob.glob(
            "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_*"
        )
    )


def resolve_gello_port(value: str) -> str:
    if value != "auto":
        return value
    ports = discover_gello_ports()
    if not ports:
        raise RuntimeError("未发现 FTDI GELLO 串口，请重新插拔并检查 /dev/serial/by-id")
    if len(ports) > 1:
        joined = "\n  ".join(ports)
        raise RuntimeError(f"发现多个 GELLO 候选串口，请用 --gello-port 指定：\n  {joined}")
    return ports[0]


def _signed_32(value: int) -> int:
    return value - (1 << 32) if value >= (1 << 31) else value


def pulses_to_rad(value: int) -> float:
    return _signed_32(int(value)) * 2.0 * math.pi / PULSES_PER_REVOLUTION


def wrapped_delta(current: float, previous: float) -> float:
    """Return the shortest signed angular change from ``previous`` to ``current``."""
    return (float(current) - float(previous) + math.pi) % (2.0 * math.pi) - math.pi


class ReadOnlyGello:
    """Read positions and health registers from a Dynamixel Protocol 2 bus."""

    def __init__(
        self,
        port: str,
        *,
        ids: Iterable[int] = range(1, 8),
        baudrate: int = 57600,
    ) -> None:
        self.port = str(port)
        self.ids = tuple(int(value) for value in ids)
        self.baudrate = int(baudrate)
        self._port_handler: Any = None
        self._packet_handler: Any = None
        self._group_read: Any = None
        self._comm_success: int | None = None

    def open(self) -> None:
        if self._port_handler is not None:
            return
        try:
            from dynamixel_sdk import (
                COMM_SUCCESS,
                GroupSyncRead,
                PacketHandler,
                PortHandler,
            )
        except ImportError as exc:
            raise RuntimeError(
                "缺少 dynamixel-sdk；请先运行 ./setup_gello_teleop_env.sh"
            ) from exc

        port_handler = PortHandler(self.port)
        if not port_handler.openPort():
            raise RuntimeError(f"无法打开 GELLO 串口：{self.port}")
        try:
            if not port_handler.setBaudRate(self.baudrate):
                raise RuntimeError(f"无法设置 GELLO 波特率：{self.baudrate}")
            # The vendored Dynamixel SDK opens the FTDI port non-blocking
            # (timeout=0), so its rxPacket() loop busy-polls until the packet
            # timeout expires. A short blocking timeout lets readPort() sleep
            # between polls, cutting CPU from ~50% per connected GELLO down to a
            # few percent while responses still arrive within 1-3 ms on this bus.
            port_handler.ser.timeout = 0.01
            packet_handler = PacketHandler(2.0)
            group_read = GroupSyncRead(
                port_handler,
                packet_handler,
                PRESENT_POSITION_ADDRESS,
                PRESENT_POSITION_LENGTH,
            )
            for motor_id in self.ids:
                if not group_read.addParam(motor_id):
                    raise RuntimeError(f"无法加入 Dynamixel ID {motor_id} 的同步读取")
            self._port_handler = port_handler
            self._packet_handler = packet_handler
            self._group_read = group_read
            self._comm_success = int(COMM_SUCCESS)
            # A ping is read-only and gives a clear error before the control loop.
            missing = []
            for motor_id in self.ids:
                _, comm_result, packet_error = packet_handler.ping(
                    port_handler, motor_id
                )
                if comm_result != COMM_SUCCESS or packet_error != 0:
                    missing.append(motor_id)
            if missing:
                raise RuntimeError(f"GELLO 电机无响应，ID={missing}")
        except Exception:
            port_handler.closePort()
            self._port_handler = None
            self._packet_handler = None
            self._group_read = None
            self._comm_success = None
            raise

    def close(self) -> None:
        if self._port_handler is not None:
            self._port_handler.closePort()
        self._port_handler = None
        self._packet_handler = None
        self._group_read = None
        self._comm_success = None

    def __enter__(self) -> "ReadOnlyGello":
        self.open()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def read_positions_rad(self) -> tuple[float, ...]:
        if self._group_read is None or self._comm_success is None:
            raise RuntimeError("GELLO 串口尚未打开")
        result = int(self._group_read.txRxPacket())
        if result != self._comm_success:
            detail = self._packet_handler.getTxRxResult(result)
            raise RuntimeError(f"GELLO 同步读取失败：{detail}")
        values = []
        for motor_id in self.ids:
            if not self._group_read.isAvailable(
                motor_id, PRESENT_POSITION_ADDRESS, PRESENT_POSITION_LENGTH
            ):
                raise RuntimeError(f"GELLO ID {motor_id} 未返回当前位置")
            raw = self._group_read.getData(
                motor_id, PRESENT_POSITION_ADDRESS, PRESENT_POSITION_LENGTH
            )
            values.append(pulses_to_rad(raw))
        return tuple(values)

    def diagnostics(self) -> list[dict[str, int | float]]:
        """Read model, mode and health registers without changing the bus."""
        if self._port_handler is None or self._packet_handler is None:
            raise RuntimeError("GELLO 串口尚未打开")
        rows: list[dict[str, int | float]] = []
        for motor_id in self.ids:
            model, comm_result, packet_error = self._packet_handler.ping(
                self._port_handler, motor_id
            )
            if comm_result != self._comm_success or packet_error != 0:
                raise RuntimeError(f"GELLO ID {motor_id} ping 失败")
            position = self._read_register(motor_id, PRESENT_POSITION_ADDRESS, 4)
            rows.append(
                {
                    "id": motor_id,
                    "model": int(model),
                    "position_deg": math.degrees(pulses_to_rad(position)),
                    "torque": self._read_register(motor_id, TORQUE_ENABLE_ADDRESS, 1),
                    "mode": self._read_register(motor_id, OPERATING_MODE_ADDRESS, 1),
                    "voltage_v": self._read_register(
                        motor_id, PRESENT_INPUT_VOLTAGE_ADDRESS, 2
                    )
                    / 10.0,
                    "temperature_c": self._read_register(
                        motor_id, PRESENT_TEMPERATURE_ADDRESS, 1
                    ),
                    "hardware_error": self._read_register(
                        motor_id, HARDWARE_ERROR_ADDRESS, 1
                    ),
                }
            )
        return rows

    def _read_register(self, motor_id: int, address: int, size: int) -> int:
        method = {
            1: self._packet_handler.read1ByteTxRx,
            2: self._packet_handler.read2ByteTxRx,
            4: self._packet_handler.read4ByteTxRx,
        }[size]
        value, comm_result, packet_error = method(
            self._port_handler, motor_id, address
        )
        if comm_result != self._comm_success or packet_error != 0:
            raise RuntimeError(
                f"读取 GELLO ID {motor_id} 寄存器 {address} 失败："
                f"comm={comm_result}, error={packet_error}"
            )
        return int(value)


@dataclass
class ClutchCalibration:
    open_rad: float
    closed_rad: float
    engage_ratio: float = 0.70
    release_ratio: float = 0.30

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (
            self.open_rad, self.closed_rad, self.engage_ratio, self.release_ratio,
        )):
            raise ValueError("夹爪标定必须为有限数值")
        travel = wrapped_delta(self.closed_rad, self.open_rad)
        if abs(travel) < math.radians(5.0):
            raise ValueError("GELLO 夹爪开合标定行程小于 5°")
        if abs(travel) >= math.pi:
            raise ValueError("GELLO 夹爪开合标定行程必须小于 180°")
        if not 0.0 <= self.release_ratio < self.engage_ratio <= 1.0:
            raise ValueError("夹爪离合阈值必须满足 0 <= release < engage <= 1")

    @property
    def travel_rad(self) -> float:
        return wrapped_delta(self.closed_rad, self.open_rad)

    def ratio(self, current_rad: float) -> float:
        return wrapped_delta(current_rad, self.open_rad) / self.travel_rad

    def update(self, current_rad: float, engaged: bool) -> bool:
        ratio = self.ratio(current_rad)
        if engaged:
            return ratio > self.release_ratio
        return ratio >= self.engage_ratio


class IncrementalJointMapper:
    """Map wrapped GELLO deltas onto a bounded, rate-limited UR target."""

    def __init__(
        self,
        *,
        joint_signs: Sequence[float],
        gains: Sequence[float],
        max_offsets_deg: Sequence[float],
        max_speed_deg_s: float | Sequence[float],
        max_input_step_deg: float,
        absolute_limit_deg: float,
        smoothing_time_s: float = 0.0,
    ) -> None:
        speeds = ([float(max_speed_deg_s)] * 6 if isinstance(max_speed_deg_s, (int, float))
                  else [float(value) for value in max_speed_deg_s])
        if len(speeds) != 6:
            raise ValueError("关节速度必须为单个数值或 6 项")
        if not all(len(values) == 6 for values in (joint_signs, gains, max_offsets_deg)):
            raise ValueError("joint_signs、gains 和 max_offsets_deg 都必须包含 6 项")
        if not all(math.isfinite(float(v)) for v in (
            *joint_signs, *gains, *max_offsets_deg, *speeds,
            max_input_step_deg, absolute_limit_deg, smoothing_time_s,
        )):
            raise ValueError("映射参数必须为有限数值")
        if any(value not in (-1, 1) for value in joint_signs):
            raise ValueError("joint_signs 只能是 -1 或 1")
        if any(float(value) < 0 for value in gains) or not any(
            float(value) > 0 for value in gains
        ):
            raise ValueError("GELLO 增益不能为负，且至少一轴必须大于 0")
        if any(float(value) <= 0 for value in max_offsets_deg):
            raise ValueError("最大遥操偏移必须大于 0")
        if min(*speeds, max_input_step_deg, absolute_limit_deg) <= 0:
            raise ValueError("速度、输入跳变和绝对限位必须大于 0")
        if not 0 <= smoothing_time_s <= 1.0:
            raise ValueError("目标平滑时间必须在 0~1 秒")
        self.smoothing_time_s = float(smoothing_time_s)
        self._smoothed_target = [0.0] * 6
        self.joint_signs = tuple(float(value) for value in joint_signs)
        self.gains = tuple(float(value) for value in gains)
        self.max_offsets_deg = tuple(float(value) for value in max_offsets_deg)
        self.max_speeds_deg_s = tuple(speeds)
        self.max_input_step_deg = float(max_input_step_deg)
        self.absolute_limit_deg = float(absolute_limit_deg)
        self.engaged = False
        self._previous_gello: tuple[float, ...] | None = None
        self._anchor_ur: tuple[float, ...] | None = None
        self._accumulated_deg = [0.0] * 6
        self._previous_target: list[float] | None = None

    def engage(
        self, gello_positions_rad: Sequence[float], ur_positions_deg: Sequence[float]
    ) -> None:
        if len(gello_positions_rad) != 6 or len(ur_positions_deg) != 6:
            raise ValueError("GELLO 和 UR 对齐位置都必须包含 6 项")
        if not all(math.isfinite(float(v)) for v in (*gello_positions_rad, *ur_positions_deg)):
            raise ValueError("对齐位置必须为有限数值")
        if any(abs(v) > self.absolute_limit_deg for v in ur_positions_deg):
            raise ValueError("UR 对齐位置超出关节限位")
        self._previous_gello = tuple(float(value) for value in gello_positions_rad)
        self._anchor_ur = tuple(float(value) for value in ur_positions_deg)
        self._accumulated_deg = [0.0] * 6
        self._previous_target = list(self._anchor_ur)
        self._smoothed_target = list(self._anchor_ur)
        self.engaged = True

    def release(self) -> None:
        self.engaged = False
        self._previous_gello = None
        self._anchor_ur = None
        self._accumulated_deg = [0.0] * 6
        self._previous_target = None
        self._smoothed_target = [0.0] * 6

    def update_motion_parameters(self, gains: Sequence[float], speeds: Sequence[float]) -> None:
        """Change future increments and rate limits without rebasing an engaged mapper."""
        gains = tuple(float(value) for value in gains)
        speeds = tuple(float(value) for value in speeds)
        if (len(gains) != 6 or len(speeds) != 6
                or any(not math.isfinite(v) or not 0 <= v <= 15 for v in gains)
                or not any(gains)
                or any(not math.isfinite(v) or not 0 < v <= (30 if i < 3 else 40)
                       for i, v in enumerate(speeds))):
            raise ValueError("实时参数无效：六轴增益须在 0~15 且至少一轴非零，速度须在各轴 UI 上限内")
        self.gains, self.max_speeds_deg_s = gains, speeds

    def update(
        self, gello_positions_rad: Sequence[float], dt: float,
        *, feedback_deg: Sequence[float] | None = None,
        max_lead_deg: float | Sequence[float] = 1.0,
        input_dt: float | None = None,
    ) -> list[float]:
        if not self.engaged or self._previous_gello is None:
            raise RuntimeError("GELLO 增量映射尚未接合")
        if self._anchor_ur is None or self._previous_target is None:
            raise RuntimeError("GELLO 增量映射内部状态不完整")
        if len(gello_positions_rad) != 6:
            raise ValueError("GELLO 输入必须包含 6 项")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("GELLO 更新时间必须大于 0")

        current = tuple(float(value) for value in gello_positions_rad)
        if not all(math.isfinite(v) for v in current):
            raise ValueError("GELLO 输入包含无效数值")
        leads = ([float(max_lead_deg)] * 6 if isinstance(max_lead_deg, (int, float))
                 else [float(value) for value in max_lead_deg])
        if len(leads) != 6 or any(not math.isfinite(v) or v <= 0 for v in leads):
            raise ValueError("UR 目标前馈范围必须为有限正数，且包含 6 项")
        if feedback_deg is not None and (
            len(feedback_deg) != 6 or not all(math.isfinite(v) for v in feedback_deg)
        ):
            raise ValueError("UR 反馈或目标前馈范围无效")
        deltas_deg = [
            math.degrees(wrapped_delta(value, previous))
            for value, previous in zip(current, self._previous_gello)
        ]
        input_limit = self.max_input_step_deg
        if input_dt is not None:
            if not math.isfinite(input_dt) or input_dt <= 0:
                raise ValueError("GELLO 采样间隔必须为有限正数")
            # Account for missed samples without changing the output speed cap.
            # Retain a 90-degree ceiling to reject ambiguous encoder jumps.
            input_limit = min(90.0, input_limit * max(1.0, input_dt * 15.0))
        if any(abs(value) > input_limit for value in deltas_deg):
            raise RuntimeError(
                "GELLO 单周期角度跳变超过限制："
                f"{[round(value, 2) for value in deltas_deg]} deg"
            )
        self._previous_gello = current

        desired = []
        alpha = (1.0 if self.smoothing_time_s == 0 else
                 -math.expm1(-min(float(dt), 0.1) / self.smoothing_time_s))
        for index, delta_deg in enumerate(deltas_deg):
            self._accumulated_deg[index] += (
                delta_deg * self.joint_signs[index] * self.gains[index]
            )
            offset_limit = self.max_offsets_deg[index]
            self._accumulated_deg[index] = max(
                -offset_limit, min(offset_limit, self._accumulated_deg[index])
            )
            candidate = self._anchor_ur[index] + self._accumulated_deg[index]
            candidate = max(-self.absolute_limit_deg, min(self.absolute_limit_deg, candidate))
            # Preserve the bounded GELLO displacement independently of UR lag.
            # Feedback lead and rate limits only shape the published target;
            # release/pause discards the remaining displacement via release().
            self._accumulated_deg[index] = candidate - self._anchor_ur[index]
            self._smoothed_target[index] += alpha * (candidate - self._smoothed_target[index])
            candidate = self._smoothed_target[index]
            if feedback_deg is not None and self.gains[index] != 0:
                candidate = max(feedback_deg[index] - leads[index],
                                min(feedback_deg[index] + leads[index], candidate))
                candidate = max(self._anchor_ur[index] - offset_limit,
                                min(self._anchor_ur[index] + offset_limit, candidate))
                candidate = max(-self.absolute_limit_deg, min(self.absolute_limit_deg, candidate))
            desired.append(candidate)

        # Cap a delayed loop to 100 ms worth of target movement so recovery from
        # a scheduler stall cannot create one large command jump.
        steps = [speed * min(float(dt), 0.1) for speed in self.max_speeds_deg_s]
        target = [
            previous + max(-max_step, min(max_step, candidate - previous))
            for previous, candidate, max_step in zip(self._previous_target, desired, steps)
        ]
        self._previous_target = target
        return target


def average_wrapped(samples: Sequence[float]) -> float:
    """Average nearby angular samples while remaining stable across 0/2π."""
    if not samples:
        raise ValueError("没有可平均的角度样本")
    reference = float(samples[0])
    return reference + sum(wrapped_delta(value, reference) for value in samples) / len(
        samples
    )


def sample_joint(reader: ReadOnlyGello, index: int, count: int = 12) -> float:
    samples = []
    for _ in range(count):
        samples.append(reader.read_positions_rad()[index])
        time.sleep(0.01)
    return average_wrapped(samples)

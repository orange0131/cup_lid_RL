#!/usr/bin/env python3
"""Incrementally teleoperate one UR arm from a read-only GELLO leader.

The default mode is diagnostic and never sends a robot command.  Real motion
requires ``--mode execute``, a ready-state check, and an interactive Enter
confirmation; the saved GELLO clutch calibration is used by default.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from robot_control.arm.ur_adapter import UrArmAdapter
from robot_control.config import load_config
from robot_control.gello_teleop import (
    ClutchCalibration,
    IncrementalJointMapper,
    ReadOnlyGello,
    resolve_gello_port,
    sample_joint,
    wrapped_delta,
)


DEFAULT_CONFIG = PROJECT_ROOT / "robot_control/config/ur_left_gello.yaml"
DEFAULT_CLUTCH_FILES = {
    "left": Path.home() / ".local/state/ur-control/gello-left.json",
    "right": Path.home() / ".local/state/ur-control/gello-right.json",
}


def side_for_pair(pair: str) -> str:
    value = str(pair).strip().lower()
    if value.endswith("left_arm"):
        return "left"
    if value.endswith("right_arm"):
        return "right"
    raise ValueError(f"不支持的机械臂 pair：{pair!r}；应为 left_arm 或 right_arm")


def side_label(side: str) -> str:
    return "左臂" if side == "left" else "右臂"


def load_saved_clutch(side: str, port: str, args: argparse.Namespace) -> ClutchCalibration:
    calibration_file = DEFAULT_CLUTCH_FILES[side]
    if not calibration_file.exists():
        raise RuntimeError(
            f"未找到{side_label(side)} GELLO 标定文件：{calibration_file}；"
            "请先运行 --clutch-calibration prompt 完成一次标定"
        )
    try:
        data = json.loads(calibration_file.read_text(encoding="utf-8"))
        if data.get("version") != 1 or data.get("port") != port:
            raise ValueError("标定文件版本或设备串口不匹配")
        return ClutchCalibration(
            open_rad=float(data["open_rad"]),
            closed_rad=float(data["closed_rad"]),
            engage_ratio=args.clutch_engage_ratio,
            release_ratio=args.clutch_release_ratio,
        )
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"{side_label(side)} GELLO 标定文件不可用：{calibration_file}: {exc}") from exc


def ros_driver_is_running() -> bool:
    try:
        result = subprocess.run(
            ["ros2", "node", "list"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return any(
        line.strip() in {"/left/controller_manager", "/right/controller_manager"}
        for line in result.stdout.splitlines()
    )


def driver_is_running() -> bool:
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            )
        except (OSError, PermissionError):
            continue
        if "dual_ur_control.launch.py" in command:
            return True
    return ros_driver_is_running()


def start_driver(side: str) -> subprocess.Popen[bytes] | None:
    if driver_is_running():
        print("检测到已有双臂/单臂 UR Driver，复用现有 Driver。", flush=True)
        return None
    script = PROJECT_ROOT / "start_dual_ur_driver.sh"
    arguments = [
        str(script),
        f"enable_left:={'true' if side == 'left' else 'false'}",
        f"enable_right:={'true' if side == 'right' else 'false'}",
    ]
    print(f"正在启动{side_label(side)} UR Driver…", flush=True)
    return subprocess.Popen(
        arguments,
        cwd=PROJECT_ROOT,
        start_new_session=True,
    )


def stop_started_driver(process: subprocess.Popen[bytes] | None) -> None:
    if process is None or process.poll() is not None:
        return
    print("正在停止本次终端启动的 UR Driver…", flush=True)
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=8.0)
    except (ProcessLookupError, TimeoutError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=3.0)
        except (ProcessLookupError, TimeoutError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def wait_for_driver(arm: UrArmAdapter, process: subprocess.Popen[bytes] | None,
                    timeout: float, side: str) -> dict:
    deadline = time.monotonic() + timeout
    started_at = time.monotonic()
    last_error = "Driver 尚未就绪"
    next_restore = time.monotonic() + 2.0
    restore_attempts = 0
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            if driver_is_running():
                print("检测到已有 UR Driver 已接管，继续复用。", flush=True)
                process = None
            elif time.monotonic() - started_at > 5.0:
                raise RuntimeError(
                    f"{side_label(side)} UR Driver 提前退出，exit_code={process.returncode}"
                )
        try:
            state = arm.check_motion_ready(f"{side_label(side)} GELLO 遥操启动", require_steady=False)
            if arm.trajectory_available(1.0):
                return state
            last_error = "轨迹控制器 action 尚未可用"
        except Exception as exc:
            last_error = str(exc)
            now = time.monotonic()
            if now >= next_restore and restore_attempts < 3:
                restore_attempts += 1
                next_restore = now + 5.0
                print(
                    f"{side_label(side)} External Control 未就绪，尝试恢复程序 "
                    f"（第 {restore_attempts}/3 次）…",
                    flush=True,
                )
                try:
                    arm.resend_robot_program(timeout=10.0)
                except Exception as restore_error:
                    last_error = f"{last_error}；恢复失败：{restore_error}"
        time.sleep(0.5)
    raise TimeoutError(f"等待{side_label(side)} UR Driver 就绪超时（{timeout:.0f}s）：{last_error}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用 GELLO 关节增量遥操一侧 UR 臂；默认仅诊断，不发送运动"
    )
    parser.add_argument(
        "--mode",
        choices=("diagnose", "monitor", "identify", "verify", "execute"),
        default="diagnose",
        help=(
            "diagnose=一次只读检查，monitor=持续读取，identify=逐轴识别 GELLO，"
            "verify=单轴真机核对，execute=六轴真实遥操"
        ),
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--pair", default="left_arm")
    parser.add_argument("--gello-port", default="auto")
    parser.add_argument("--baudrate", type=int, default=57600)
    parser.add_argument(
        "--start-driver",
        action="store_true",
        help="execute 模式下自动启动所选单臂 Driver，退出时一并停止",
    )
    parser.add_argument(
        "--driver-timeout",
        type=float,
        default=45.0,
        help="等待 UR Driver 就绪的最长秒数",
    )
    parser.add_argument(
        "--clutch-calibration",
        choices=("saved", "prompt"),
        default="saved",
        help="execute 模式使用已有标定；prompt 会现场重新采集开合位置",
    )
    parser.add_argument(
        "--joint",
        type=int,
        choices=range(1, 7),
        help="verify 模式要验证的关节号（1~6）",
    )
    parser.add_argument("--rate-hz", type=float, default=30.0)
    parser.add_argument("--command-horizon-s", type=float, default=0.20)
    parser.add_argument("--smoothing-time-s", type=float, default=0.15,
                        help="目标平滑时间常数（秒），0 关闭；不改变最终增量映射")
    parser.add_argument(
        "--joint-signs",
        type=int,
        nargs=6,
        default=(1, 1, -1, 1, 1, 1),
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
    )
    parser.add_argument(
        "--gains",
        type=float,
        nargs=6,
        default=(1, 1, 1, 1, 1, 1),
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
    )
    parser.add_argument(
        "--max-offset-deg",
        type=float,
        nargs=6,
        default=(10, 10, 10, 10, 10, 10),
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        help="每次夹爪接合期间，相对接合姿态的最大偏移",
    )
    parser.add_argument("--max-speed-deg-s", type=float, default=3.0)
    parser.add_argument("--max-input-step-deg", type=float, default=15.0)
    parser.add_argument("--max-tracking-error-deg", type=float, default=5.0)
    parser.add_argument("--status-period-s", type=float, default=0.5)
    parser.add_argument("--clutch-engage-ratio", type=float, default=0.70)
    parser.add_argument("--clutch-release-ratio", type=float, default=0.30)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not 1.0 <= args.rate_hz <= 35.0:
        raise ValueError("--rate-hz 必须在 1~35 Hz；当前串口实测建议 30 Hz")
    if not 0.05 <= args.command_horizon_s <= 2.0:
        raise ValueError("--command-horizon-s 必须在 0.05~2.0 s")
    if args.status_period_s <= 0 or args.max_tracking_error_deg <= 0:
        raise ValueError("状态周期和跟踪误差阈值必须大于 0")
    if args.driver_timeout <= 0:
        raise ValueError("--driver-timeout 必须大于 0")
    if args.start_driver and args.mode != "execute":
        raise ValueError("--start-driver 只能用于 execute 模式")
    if args.mode == "verify" and args.joint is None:
        raise ValueError("--mode verify 必须同时指定 --joint 1~6")
    if args.mode in {"verify", "execute"} and args.rate_hz < 5:
        raise ValueError("流式遥操要求至少 5 Hz，建议 30 Hz")


def print_gello_diagnostics(reader: ReadOnlyGello) -> None:
    print(f"GELLO 串口：{reader.port}")
    print("ID  Model  Position(deg)  Torque  Mode  Voltage  Temp  HWErr")
    for row in reader.diagnostics():
        print(
            f"{row['id']:>2}  {row['model']:>5}  {row['position_deg']:>13.2f}"
            f"  {row['torque']:>6}  {row['mode']:>4}"
            f"  {row['voltage_v']:>6.1f}V  {row['temperature_c']:>3}C"
            f"  {row['hardware_error']:>5}"
        )


def print_ur_status(state: dict, side: str) -> None:
    scaling = state.get("speed_scaling")
    scaling_text = "未知" if scaling is None else f"{float(scaling) * 100.0:.1f}%"
    print(
        f"UR {side_label(side)}："
        f"mode={state['mode']} safety={state['safety']} remote={state['remote']} "
        f"program={state['program_running']} scaling={scaling_text} "
        f"steady={state['steady']}"
    )
    print(
        "UR 关节角(deg)："
        f"{[round(value, 2) for value in state['joint_positions']]}"
    )


def find_running_ui() -> list[int]:
    matches = []
    own_pid = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == own_pid:
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            )
        except (OSError, PermissionError):
            continue
        if "dual_ur_control_ui.py" in command:
            matches.append(int(entry.name))
    return matches


@contextmanager
def exclusive_session(side: str) -> Iterator[None]:
    lock_path = f"/tmp/ur_{side}_gello_teleop.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"已有一个{side_label(side)} GELLO 遥操进程正在运行") from exc
        yield
    finally:
        os.close(descriptor)


def calibrate_clutch(reader: ReadOnlyGello, args: argparse.Namespace) -> ClutchCalibration:
    print("\n夹爪作为遥操离合：握紧才控制，松开即保持并重新对齐零点。")
    input("完全松开 GELLO 夹爪并保持，然后按 Enter 采样：")
    open_rad = sample_joint(reader, 6)
    input("完全握紧 GELLO 夹爪并保持，然后按 Enter 采样：")
    closed_rad = sample_joint(reader, 6)
    calibration = ClutchCalibration(
        open_rad=open_rad,
        closed_rad=closed_rad,
        engage_ratio=args.clutch_engage_ratio,
        release_ratio=args.clutch_release_ratio,
    )
    print(
        f"夹爪标定：open={math.degrees(open_rad):.2f}°，"
        f"closed={math.degrees(closed_rad):.2f}°，"
        f"行程={math.degrees(calibration.travel_rad):+.2f}°"
    )
    input("现在松开夹爪，把 GELLO 放到舒适姿态，然后按 Enter：")
    current = reader.read_positions_rad()[6]
    if calibration.ratio(current) > calibration.release_ratio:
        raise RuntimeError("夹爪仍未完全松开，拒绝进入遥操待机")
    return calibration


def run_diagnose(reader: ReadOnlyGello, args: argparse.Namespace) -> int:
    side = side_for_pair(args.pair)
    print_gello_diagnostics(reader)
    arm = UrArmAdapter(load_config(args.config).pair(args.pair).arm)
    try:
        arm.connect()
        state = arm.check_motion_ready("GELLO 遥操诊断")
        if not arm.trajectory_available(1.0):
            raise RuntimeError(f"轨迹控制器不可用：{arm.config.trajectory_action}")
        print_ur_status(state, side)
        print(f"流式命令 topic：{arm.trajectory_command_topic}")
        print("诊断通过；本次没有发送任何运动指令。")
        return 0
    except Exception as exc:
        print(f"UR 诊断未通过：{exc}", file=sys.stderr)
        print("GELLO 本身已完成只读检查，本次没有发送任何运动指令。")
        return 2
    finally:
        arm.close()


def run_monitor(reader: ReadOnlyGello, args: argparse.Namespace) -> int:
    print_gello_diagnostics(reader)
    print("持续只读监视 GELLO；按 Ctrl+C 退出。")
    period = 1.0 / args.rate_hz
    next_print = 0.0
    while True:
        started = time.monotonic()
        positions = reader.read_positions_rad()
        if started >= next_print:
            print(
                "GELLO(deg)："
                f"{[round(math.degrees(value), 2) for value in positions]}"
            )
            next_print = started + 0.25
        time.sleep(max(0.0, period - (time.monotonic() - started)))


def run_identify(reader: ReadOnlyGello) -> int:
    """Interactively identify which motor channel each physical joint moves."""
    if not sys.stdin.isatty():
        raise RuntimeError("逐轴识别必须在交互式终端中运行")
    print_gello_diagnostics(reader)
    print(
        "\n这是纯只读测试，不连接 UR。按从 GELLO 基座到腕部的顺序逐轴操作；"
        "每次只动一个物理关节，夹爪保持松开。"
    )
    results = []
    for physical_joint in range(1, 7):
        input(
            f"\n将 GELLO 放稳，准备测试物理关节 J{physical_joint}，按 Enter 记录起点："
        )
        start = reader.read_positions_rad()[:6]
        input(
            f"只移动物理关节 J{physical_joint} 约 10°~20°并保持，按 Enter 记录终点："
        )
        end = reader.read_positions_rad()[:6]
        deltas = [
            math.degrees(wrapped_delta(value, origin))
            for value, origin in zip(end, start)
        ]
        dominant_index = max(range(6), key=lambda index: abs(deltas[index]))
        dominant_delta = deltas[dominant_index]
        other_peak = max(
            abs(value) for index, value in enumerate(deltas) if index != dominant_index
        )
        passed = abs(dominant_delta) >= 3.0 and abs(dominant_delta) >= other_peak * 2.0
        results.append((physical_joint, dominant_index + 1, dominant_delta, other_peak, passed))
        print(
            f"读取变化(deg)={[round(value, 2) for value in deltas]}；"
            f"主通道=ID {dominant_index + 1} ({dominant_delta:+.2f}°)；"
            f"{'清晰' if passed else '不清晰，请重测'}"
        )
        input("把该关节放回舒适位置，按 Enter 继续：")

    print("\nGELLO 物理关节 → Dynamixel 通道汇总：")
    for physical, channel, delta, other_peak, passed in results:
        print(
            f"  物理 J{physical} -> ID {channel}，"
            f"主变化={delta:+.2f}°，其余最大={other_peak:.2f}°，"
            f"结果={'通过' if passed else '需重测'}"
        )
    if all(item[-1] and item[0] == item[1] for item in results):
        print("GELLO 的物理 J1~J6 与读取 ID1~ID6 一一对应。")
        return 0
    print("检测到轴号不一致或动作耦合；先不要进行六轴遥操。", file=sys.stderr)
    return 4


def run_execute(reader: ReadOnlyGello, args: argparse.Namespace) -> int:
    if not sys.stdin.isatty():
        raise RuntimeError("真实遥操必须在交互式终端中运行")
    ui_pids = find_running_ui()
    if ui_pids:
        raise RuntimeError(
            f"检测到双 UR UI 正在运行（PID={ui_pids}）；关闭 UI 后再启动遥操，"
            "避免两个运动命令源同时存在"
        )

    side = side_for_pair(args.pair)
    print_gello_diagnostics(reader)
    config = load_config(args.config).pair(args.pair).arm
    arm = UrArmAdapter(config)
    started_driver: subprocess.Popen[bytes] | None = None
    verify_joint = args.joint if args.mode == "verify" else None
    effective_gains = list(args.gains)
    effective_offsets = list(args.max_offset_deg)
    effective_speed = float(args.max_speed_deg_s)
    if verify_joint is not None:
        effective_gains = [
            value if index == verify_joint - 1 else 0.0
            for index, value in enumerate(effective_gains)
        ]
        effective_offsets = [min(value, 5.0) for value in effective_offsets]
        effective_speed = min(effective_speed, 2)
    mapper = IncrementalJointMapper(
        joint_signs=args.joint_signs,
        gains=effective_gains,
        max_offsets_deg=effective_offsets,
        max_speed_deg_s=effective_speed,
        max_input_step_deg=args.max_input_step_deg,
        absolute_limit_deg=config.joint_limit_deg,
        smoothing_time_s=args.smoothing_time_s,
    )
    verification_anchor: list[float] | None = None
    verification_gello_anchor: list[float] | None = None
    try:
        if args.start_driver:
            started_driver = start_driver(side)
        arm.connect()
        state = wait_for_driver(arm, started_driver, args.driver_timeout, side)
        print_ur_status(state, side)
        clutch = (
            calibrate_clutch(reader, args)
            if args.clutch_calibration == "prompt"
            else load_saved_clutch(side, reader.port, args)
        )
        print(
            f"{side_label(side)} GELLO 已加载夹爪标定："
            f"open={math.degrees(clutch.open_rad):.2f}°，"
            f"closed={math.degrees(clutch.closed_rad):.2f}°"
        )
        if verify_joint is not None:
            print(
                f"\n单轴验证模式：只允许 GELLO J{verify_joint} → "
                f"UR J{verify_joint}；其余五个 UR 目标保持接合时的位置。"
            )
        print(
            "\n安全边界："
            f"每次接合最大偏移={effective_offsets}°，"
            f"目标速度≤{effective_speed:.2f}°/s，"
            f"跟踪误差≤{args.max_tracking_error_deg:.2f}°。"
        )
        print("本功能没有碰撞检测；清空工作区，并让另一台机械臂保持安全距离。")
        input(f"确认急停可用且{side_label(side)}周围无人后，按 Enter 进入遥操待机：")

        print("遥操待机：握紧 GELLO 夹爪接合；松开夹爪保持；Ctrl+C 退出。")
        # Share the UI's recovery loop so CLI and UI cannot diverge on safety,
        # re-engagement, serial retries or scheduling delays.
        from PyQt5.QtCore import Qt
        from robot_control.ui_backend import DashboardMonitor, GelloWorker

        worker = GelloWorker(side, config)
        worker._reader = reader
        worker._port = reader.port
        worker._baudrate = reader.baudrate
        worker._calibration = clutch
        worker._calibration_port = reader.port
        worker._arm = arm
        worker._mapper = mapper
        worker._teleop = True
        worker._wait_release = True
        worker._settings = {
            "max_tracking_error_deg": args.max_tracking_error_deg,
            "command_horizon_s": args.command_horizon_s,
            "rate_hz": args.rate_hz,
        }
        worker.log.connect(lambda message: print(message, flush=True), Qt.DirectConnection)
        worker.failed.connect(lambda side, error: print(error, file=sys.stderr), Qt.DirectConnection)
        last_report = 0.0
        was_engaged = False

        def report(side: str, snapshot: object) -> None:
            nonlocal last_report, was_engaged, verification_anchor, verification_gello_anchor
            value = dict(snapshot)
            engaged = bool(value.get("clutch"))
            try:
                feedback = arm.stream_state()["joint_positions"]
            except Exception:
                return
            if engaged and not was_engaged:
                verification_anchor = feedback
                verification_gello_anchor = value.get("positions_deg")
            was_engaged = engaged
            now = time.monotonic()
            if now - last_report < args.status_period_s:
                return
            last_report = now
            print(f"[{value.get('mode')}] {value.get('reason', '')} "
                  f"周期={value.get('loop_ms', 0):.0f}ms 读失败={value.get('read_errors', 0)}", flush=True)
            if verify_joint and engaged and verification_anchor and verification_gello_anchor:
                i = verify_joint - 1
                target = value.get("target_deg") or feedback
                positions = value.get("positions_deg") or verification_gello_anchor
                other_drift = max(abs(q - a) for j, (q, a) in enumerate(zip(feedback, verification_anchor)) if j != i)
                print(f"[验证 J{verify_joint}] GELLO变化={positions[i] - verification_gello_anchor[i]:+.2f}° "
                      f"target={target[i]:.2f}° feedback={feedback[i]:.2f}° "
                      f"该轴变化={feedback[i] - verification_anchor[i]:+.2f}° 其余轴最大漂移={other_drift:.2f}°", flush=True)

        worker.state_updated.connect(report, Qt.DirectConnection)
        monitor = DashboardMonitor({side: config})
        monitor.updated.connect(worker.receive_dashboard, Qt.DirectConnection)
        try:
            worker._acquire_port_lock(reader.port)
            monitor.start()
            worker.run()  # Main thread keeps Ctrl+C responsive; ROS has its own executor.
        finally:
            worker._disconnect()
            monitor.stop()
            monitor.wait(7000)
    except KeyboardInterrupt:
        print("遥操已退出。")
        return 0
    finally:
        mapper.release()
        arm.close()
        stop_started_driver(started_driver)


def main() -> int:
    args = build_parser().parse_args()
    validate_args(args)
    side = side_for_pair(args.pair)
    system_config = load_config(args.config)
    if system_config.ros_domain_id is not None:
        configured_domain = str(system_config.ros_domain_id)
        if os.environ.get("ROS_DOMAIN_ID") != configured_domain:
            print(f"ROS_DOMAIN_ID={configured_domain}（来自 {args.config}）")
        os.environ["ROS_DOMAIN_ID"] = configured_domain
    port = resolve_gello_port(args.gello_port)
    with exclusive_session(side), ReadOnlyGello(
        port, baudrate=args.baudrate
    ) as reader:
        if args.mode == "diagnose":
            return run_diagnose(reader, args)
        if args.mode == "monitor":
            return run_monitor(reader, args)
        if args.mode == "identify":
            return run_identify(reader)
        return run_execute(reader, args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已退出。", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"GELLO 遥操失败：{exc}", file=sys.stderr)
        raise SystemExit(1)

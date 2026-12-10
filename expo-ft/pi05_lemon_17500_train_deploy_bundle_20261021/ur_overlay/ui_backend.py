"""Threaded backend used by the PyQt5 dual-UR control panel."""

from __future__ import annotations

import copy
import fcntl
import json
import math
import os
import queue
import signal
import socket
import threading
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from PyQt5.QtCore import QObject, QProcess, QThread, pyqtSignal

from .arm.ur_adapter import SMOOTH_TIME_SCALE, UrArmAdapter
from .action_library import validate_hand_point
from .hand.ros_hand_client import RosHandClient
from .hand.driver_process import HandDriverProcess
from .gello_teleop import (
    ClutchCalibration,
    IncrementalJointMapper,
    ReadOnlyGello,
    resolve_gello_port,
    sample_joint,
    wrapped_delta,
)


# GELLO leader hardware is fixed in this workcell. These values are only a
# fallback when the per-device calibration file is absent; the file wins.
DEFAULT_GELLO_CLUTCH = {
    "left": (3.507958398591263, 2.5172624729203372),
    "right": (3.470631532591263, 2.531068300011308),
}


DASHBOARD_COMMANDS = (
    "get robot model",
    "robotmode",
    "safetymode",
    "is in remote control",
    "programState",
)


def dashboard_exchange(
    ip: str,
    commands: tuple[str, ...],
    *,
    port: int = 29999,
    timeout: float = 1.0,
) -> dict[str, str]:
    responses: dict[str, str] = {}
    deadline = time.monotonic() + timeout
    with socket.create_connection((ip, port), timeout=timeout) as connection:
        connection.settimeout(max(0.001, deadline - time.monotonic()))
        stream = connection.makefile("rwb", buffering=0)
        banner = stream.readline().decode("utf-8", errors="replace").strip()
        if "Universal Robots Dashboard Server" not in banner:
            raise RuntimeError(f"Dashboard 握手异常：{banner!r}")
        for command in commands:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Dashboard 批量查询超时")
            connection.settimeout(remaining)
            stream.write(f"{command}\n".encode("ascii"))
            response = stream.readline().decode("utf-8", errors="replace").strip()
            if not response:
                raise RuntimeError(f"Dashboard 命令未返回：{command}")
            responses[command] = response
    return responses


def _dashboard_value(response: str) -> str:
    return response.split(":", 1)[1].strip() if ":" in response else response.strip()


class DashboardMonitor(QThread):
    updated = pyqtSignal(str, object)
    log = pyqtSignal(str)
    command_finished = pyqtSignal(str, str)
    command_failed = pyqtSignal(str, str)

    def __init__(self, arms: dict[str, Any], parent: QObject | None = None):
        super().__init__(parent)
        self.arms = arms
        self._stop_event = threading.Event()
        self._commands: queue.Queue[tuple[str, str]] = queue.Queue()

    def stop(self) -> None:
        self._stop_event.set()

    def request_stop_program(self, side: str) -> None:
        self._commands.put((side, "stop"))

    def _run_pending_commands(self) -> None:
        while True:
            try:
                side, command = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                config = self.arms[side]
                response = dashboard_exchange(
                    config.ip,
                    (command,),
                    port=int(config.dashboard_port),
                    timeout=float(config.dashboard_timeout),
                )[command]
                self.command_finished.emit(side, response)
            except Exception as exc:
                self.command_failed.emit(side, str(exc))

    def run(self) -> None:
        # A disconnected second arm must not delay the first arm's safety poll.
        def poll(side: str, config: Any) -> None:
            while not self._stop_event.is_set():
                try:
                    raw = dashboard_exchange(
                        config.ip,
                        DASHBOARD_COMMANDS,
                        port=int(config.dashboard_port),
                        timeout=min(float(config.dashboard_timeout), 1.0),
                    )
                    remote_text = _dashboard_value(raw["is in remote control"]).lower()
                    snapshot = {
                        "online": True,
                        "ip": config.ip,
                        "model": _dashboard_value(raw["get robot model"]),
                        "mode": _dashboard_value(raw["robotmode"]).upper(),
                        "safety": _dashboard_value(raw["safetymode"]).upper(),
                        "remote": remote_text in {"true", "yes", "1"},
                        "program": _dashboard_value(raw["programState"]).upper(),
                        "updated_at": time.time(),
                        "error": "",
                    }
                except Exception as exc:
                    snapshot = {
                        "online": False,
                        "ip": config.ip,
                        "updated_at": time.time(),
                        "error": str(exc),
                    }
                self.updated.emit(side, snapshot)
                self._stop_event.wait(0.5)

        with ThreadPoolExecutor(max_workers=len(self.arms)) as pool:
            futures = [pool.submit(poll, side, config) for side, config in self.arms.items()]
            while not self._stop_event.is_set():
                self._run_pending_commands()
                self._stop_event.wait(0.05)
            for future in futures:
                future.result()


class ArmWorker(QThread):
    state_updated = pyqtSignal(str, object)
    operation_started = pyqtSignal(str, str, str)
    operation_finished = pyqtSignal(str, str, object)
    operation_failed = pyqtSignal(str, str, str)
    log = pyqtSignal(str)

    def __init__(self, side: str, config: Any, parent: QObject | None = None):
        super().__init__(parent)
        self.side = side
        self.config = config
        self._stop_event = threading.Event()
        self._commands: queue.Queue[tuple[str, str, dict[str, Any]]] = queue.Queue()
        self._adapter: UrArmAdapter | None = None
        self._snapshot_lock = threading.Lock()
        self._latest_snapshot: dict[str, Any] = {
            "driver_connected": False,
            "ros_client_connected": False,
            "busy": False,
            "error": "尚未连接 ROS Driver",
        }

    def submit(self, kind: str, **payload: Any) -> str:
        operation_id = uuid.uuid4().hex
        self._commands.put((operation_id, kind, payload))
        return operation_id

    def latest_snapshot(self) -> dict[str, Any]:
        with self._snapshot_lock:
            return copy.deepcopy(self._latest_snapshot)

    def teleop_adapter(self) -> UrArmAdapter | None:
        return self._adapter

    def _emit_state(self, **values: Any) -> None:
        with self._snapshot_lock:
            self._latest_snapshot.update(values)
            snapshot = copy.deepcopy(self._latest_snapshot)
        self.state_updated.emit(self.side, snapshot)

    def stop(self) -> None:
        self._stop_event.set()
        self.request_cancel()

    def request_cancel(self) -> None:
        adapter = self._adapter
        if adapter is None:
            self.log.emit(f"{self.side}: 当前没有可取消的 ROS 机械臂客户端")
            return

        def cancel() -> None:
            try:
                accepted = adapter.cancel_active_motion()
                text = "轨迹取消请求已受理" if accepted else "当前没有活动轨迹"
                self.log.emit(f"{self.side}: {text}")
            except Exception as exc:
                self.log.emit(f"{self.side}: 取消轨迹失败：{exc}")

        threading.Thread(target=cancel, name=f"cancel_{self.side}", daemon=True).start()

    def _connect_adapter(self) -> bool:
        if self._adapter is not None:
            return True
        adapter = UrArmAdapter(self.config)
        try:
            # An idle monitoring UI must not reserve the streaming command topic.
            adapter.connect(stream_publisher=False)
        except Exception as exc:
            adapter.close()
            self._emit_state(
                driver_connected=False,
                ros_client_connected=False,
                action_available=False,
                error=str(exc),
            )
            return False
        self._adapter = adapter
        self._emit_state(ros_client_connected=True, error="等待 UR 关节反馈")
        self.log.emit(f"{self.side}: ROS 客户端已建立，等待 namespaced Driver 数据")
        return True

    def _poll(self) -> None:
        if self._adapter is None:
            return
        try:
            state = self._adapter.stream_state()
            trajectory_server_available = self._adapter.trajectory_available(0.0)
            motion_interface_ready = bool(
                trajectory_server_available
                and state.get("program_running") is True
                and state.get("reverse_connected") is not False
                and float(state.get("speed_scaling") or 0.0) > 0.001
            )
            state.update(
                {
                    "driver_connected": True,
                    "ros_client_connected": True,
                    "trajectory_server_available": trajectory_server_available,
                    "action_available": motion_interface_ready,
                    "updated_at": time.time(),
                    "error": "",
                }
            )
            self._emit_state(**state)
        except Exception as exc:
            trajectory_server_available = False
            try:
                trajectory_server_available = self._adapter.trajectory_available(0.0)
            except Exception:
                pass
            self._emit_state(
                driver_connected=False,
                ros_client_connected=self._adapter is not None,
                trajectory_server_available=trajectory_server_available,
                action_available=False,
                updated_at=time.time(),
                error=str(exc),
            )

    def _require_ready(self, label: str) -> dict[str, Any]:
        if self._adapter is None:
            raise RuntimeError("ROS 机械臂客户端未连接")
        state = self._adapter.check_motion_ready(label)
        if not self._adapter.trajectory_available(1.0):
            raise RuntimeError(f"轨迹 Action 不可用：{self.config.trajectory_action}")
        return state

    def _execute(self, kind: str, payload: dict[str, Any]) -> Any:
        if kind == "capture":
            adapter = self._adapter or UrArmAdapter(self.config)
            return adapter.capture_joint_position()
        if self._adapter is None:
            raise RuntimeError("ROS 机械臂客户端未连接")
        if kind == "check":
            return self._require_ready("UI 运动前检查")
        if kind == "test_point":
            cancel = payload["cancel_event"]
            velocity = float(payload["velocity_deg_s"])
            if not math.isfinite(velocity) or not 0 < velocity <= 30:
                raise ValueError("测试速度必须在 0~30 deg/s")
            if cancel.is_set() or self._stop_event.is_set():
                raise RuntimeError("单点测试已取消")
            self._require_ready("草稿单点测试")
            self._adapter.move_joint(payload["point"], velocity=velocity, smooth=True, cancel_event=cancel)
            return {"tested": True}
        if kind == "resend_program":
            try:
                return self._adapter.resend_robot_program(cancel_event=payload.get("cancel_event"))
            finally:
                # Recovery can publish a hold; the idle UI must release that endpoint.
                self._adapter.release_stream_publisher()
        if kind == "home":
            cancel = payload["cancel_event"]
            velocity = float(payload["velocity_deg_s"])
            if not math.isfinite(velocity) or not 0 < velocity <= 40:
                raise ValueError("Home 速度必须在 0~40 deg/s")
            try:
                deadline = time.monotonic() + 10.0
                # Teleop has acknowledged stopping; allow the hold to settle.
                while True:
                    if cancel.is_set() or self._stop_event.is_set():
                        raise RuntimeError("返回 Home 已取消")
                    if self._adapter.stream_state()["steady"]:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("等待机械臂静止超时，未返回 Home")
                    cancel.wait(0.05)
                self._require_ready("返回 Home")
                payload["ready_gate"].set()
                while not all(gate.is_set() for gate in payload["ready_gates"]):
                    if cancel.is_set() or self._stop_event.is_set():
                        raise RuntimeError("返回 Home 已取消")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("等待另一侧 Home 检查超时")
                    cancel.wait(0.05)
                self._adapter.move_joint(payload["point"], velocity=velocity,
                                         smooth=True, cancel_event=cancel)
                return {"home": True}
            except Exception:
                cancel.set()
                raise
        if kind == "small_test":
            joint = int(payload["joint"])
            delta = float(payload["delta_deg"])
            velocity = float(payload["velocity_deg_s"])
            if not 1 <= joint <= 6:
                raise ValueError("关节号必须在 1~6")
            if delta == 0 or abs(delta) > 5.0:
                raise ValueError("UI 小幅测试角度必须在 ±5° 内且不能为 0")
            if velocity <= 0 or velocity > 10.0:
                raise ValueError("UI 小幅测试速度必须在 0~10 deg/s")
            current = list(self._require_ready("UI 小幅往返测试")["joint_positions"])
            target = list(current)
            target[joint - 1] += delta
            self.log.emit(
                f"{self.side}: 小幅测试，关节{joint} {delta:+.3f}°，开始第一段"
            )
            self._adapter.move_joint(target, velocity=velocity)
            self.log.emit(f"{self.side}: 返回测试前位置")
            self._adapter.move_joint(current, velocity=velocity)
            return {"start": current, "target": target, "returned": True}
        if kind == "execute_points":
            points = payload["points"]
            velocity = float(payload["velocity_deg_s"])
            if not math.isfinite(velocity) or velocity <= 0 or velocity > 30.0:
                raise ValueError("UI 执行速度必须在 0~30 deg/s")
            state = self._require_ready("UI 动作执行")
            scaling = float(state["speed_scaling"])
            self.log.emit(
                f"{self.side}: 基准速度 {velocity:.2f} deg/s，平滑时长缩放 {SMOOTH_TIME_SCALE:.0%}，"
                f"UR 速度缩放 {scaling:.0%}，缩放后速度上限约 {velocity * scaling / SMOOTH_TIME_SCALE:.2f} deg/s；"
                f"五次曲线平滑过渡，每段最短 {self.config.min_trajectory_duration * SMOOTH_TIME_SCALE:.2f}s，逐点停稳。"
            )
            for index, point in enumerate(points):
                if self._stop_event.is_set():
                    raise RuntimeError("UI 正在退出，动作中止")
                self.log.emit(
                    f"{self.side}: 执行动作点 {index + 1}/{len(points)}"
                )
                self._adapter.move_joint(point, velocity=velocity, smooth=True, cancel_event=self._stop_event)
            return {"completed_points": len(points)}
        raise ValueError(f"未知 UI 操作：{kind}")

    def run(self) -> None:
        next_connect = 0.0
        next_poll = 0.0
        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                if self._adapter is None and now >= next_connect:
                    if not self._connect_adapter():
                        next_connect = now + 2.0
                try:
                    operation_id, kind, payload = self._commands.get(timeout=0.05)
                except queue.Empty:
                    operation_id = kind = ""
                    payload = {}
                if kind:
                    self._emit_state(busy=True)
                    self.operation_started.emit(self.side, operation_id, kind)
                    try:
                        result = self._execute(kind, payload)
                        self.operation_finished.emit(self.side, operation_id, result)
                    except Exception as exc:
                        self.operation_failed.emit(self.side, operation_id, str(exc))
                    finally:
                        self._emit_state(busy=False)
                        next_poll = 0.0
                now = time.monotonic()
                if self._adapter is not None and now >= next_poll and not self._latest_snapshot.get("busy"):
                    self._poll()
                    next_poll = time.monotonic() + 0.5
        finally:
            if self._adapter is not None:
                self._adapter.close()
            self._adapter = None


class HandWorker(QThread):
    """Keep the O30 ROS client off the UI thread."""

    state_updated = pyqtSignal(str, object)
    operation_started = pyqtSignal(str, str, str)
    operation_finished = pyqtSignal(str, str, object)
    operation_failed = pyqtSignal(str, str, str)
    log = pyqtSignal(str)

    def __init__(self, config: Any, parent: QObject | None = None):
        super().__init__(parent)
        self.side = f"{config.side}_hand"
        self.side_label = "左手" if config.side == "left" else "右手"
        self.config = config
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._commands: queue.Queue[tuple[str, str, dict[str, Any]]] = queue.Queue()
        self._client: RosHandClient | None = None
        self._busy = False
        self._driver = HandDriverProcess(config, self.log.emit)
        self._connection_error = ""

    def submit(self, kind: str, **payload: Any) -> str:
        operation_id = uuid.uuid4().hex
        self._commands.put((operation_id, kind, payload))
        return operation_id

    def stop(self) -> None:
        self._stop_event.set()
        self._cancel_event.set()

    def request_cancel(self) -> None:
        self._cancel_event.set()
        self.log.emit(f"{self.side}: 已请求在当前姿态稳定后停止后续点")

    def _connect_client(self) -> None:
        client = RosHandClient(self.config)
        client.connect()
        self._client = client
        self.log.emit(
            f"{self.side}: ROS 客户端已建立，等待 {client.state_topic}"
        )

    def _ensure_driver(self) -> None:
        self._connection_error = ""
        if self._driver.is_running():
            return
        # Allow DDS discovery before deciding whether another process owns the hand.
        if self._stop_event.wait(1.0):
            return
        if self._client.node.count_publishers(self._client.state_topic):
            self.log.emit(f"{self.side}: 已发现{self.side_label} ROS Driver，复用现有连接。")
            return
        channel = getattr(self.config, "channel", f"device {self.config.canfd_device}")
        self.log.emit(f"{self.side}: 自动启动 O30 Driver（{self.config.comm_type}，{channel}，"
                      "连接时不发送初始姿态）。")
        self._driver.start()

    def _emit_state(self) -> None:
        state = self._client.get_state() if self._client is not None else None
        age = time.monotonic() - state.received_at if state is not None else None
        ready = bool(state is not None and age <= float(self.config.state_timeout))
        process = self._driver.process
        driver_state = "RUNNING" if self._driver.is_running() else (
            "ERROR" if process is not None else "EXTERNAL" if ready else "WAITING"
        )
        if driver_state == "ERROR":
            channel = getattr(self.config, "channel", f"device {self.config.canfd_device}")
            error = self._connection_error or (
                f"O30 Driver 已退出（{process.returncode}，{self.config.comm_type}/{channel}）；"
                "请检查手供电、CAN线和CAN ID"
            )
        else:
            error = self._connection_error or f"等待{self.side_label}反馈：/cb_{self.config.side}_hand_state"
        self.state_updated.emit(
            self.side,
            {
                "ready": ready,
                "busy": self._busy,
                "positions": list(state.positions) if state is not None else None,
                "feedback_age_s": age,
                "updated_at": time.time(),
                "driver_state": driver_state,
                "error": "" if ready else error,
            },
        )

    def _require_state(self):
        if self._client is None:
            raise RuntimeError(f"{self.side_label} ROS 客户端未连接")
        return self._client.wait_ready(timeout=3.0)

    def _execute(self, kind: str, payload: dict[str, Any]) -> Any:
        if kind == "connect":
            self._ensure_driver()
            return {"connecting": True}
        if kind == "check":
            state = self._require_state()
            return {
                "positions": list(state.positions),
                "feedback_age_s": time.monotonic() - state.received_at,
            }
        if kind == "capture":
            state = self._require_state()
            return {
                "positions": validate_hand_point(state.positions),
                "captured_at": time.time() - max(0.0, time.monotonic() - state.received_at),
            }
        if kind == "test_point":
            cancel = payload["cancel_event"]
            if cancel.is_set() or self._stop_event.is_set():
                raise RuntimeError("手单点测试已取消")
            self._require_state()
            self._client.move_position(
                validate_hand_point(payload["point"]), wait=True,
                cancel_event=cancel,
            )
            return {"tested": True}
        if kind == "execute_points":
            if self._client is None:
                raise RuntimeError(f"{self.side_label} ROS 客户端未连接")
            self._cancel_event.clear()
            points = payload["points"]
            for index, point in enumerate(points):
                if self._stop_event.is_set() or self._cancel_event.is_set():
                    raise RuntimeError(f"{self.side_label}动作序列已停止")
                self.log.emit(f"{self.side}: 执行动作点 {index + 1}/{len(points)}")
                self._client.move_position(point, wait=True, timeout=10.0,
                                           cancel_event=self._cancel_event)
            return {"completed_points": len(points)}
        raise ValueError(f"未知{self.side_label} UI 操作：{kind}")

    def run(self) -> None:
        try:
            self._connect_client()
            try:
                self._ensure_driver()
            except Exception as exc:
                self._connection_error = str(exc)
                self.log.emit(f"{self.side}: 自动连接失败：{exc}")
            while not self._stop_event.is_set():
                try:
                    operation_id, kind, payload = self._commands.get(timeout=0.1)
                except queue.Empty:
                    operation_id = kind = ""
                    payload = {}
                if kind:
                    self._busy = True
                    self.operation_started.emit(self.side, operation_id, kind)
                    try:
                        self.operation_finished.emit(
                            self.side, operation_id, self._execute(kind, payload)
                        )
                    except Exception as exc:
                        self.operation_failed.emit(self.side, operation_id, str(exc))
                    finally:
                        self._busy = False
                self._emit_state()
        except Exception as exc:
            self.state_updated.emit(
                self.side,
                {"ready": False, "busy": False, "positions": None, "error": str(exc)},
            )
        finally:
            self._driver.stop()
            if self._client is not None:
                self._client.disconnect()
            self._client = None


class GelloWorker(QThread):
    """Read GELLO continuously and optionally drive one UR through a clutch."""

    state_updated = pyqtSignal(str, object)
    log = pyqtSignal(str)
    failed = pyqtSignal(str, str)
    paused = pyqtSignal(str, str)
    teleop_stopped = pyqtSignal(str, bool)

    def __init__(self, side: str, arm_config: Any, parent: QObject | None = None,
                 arm_provider: Callable[[], UrArmAdapter | None] | None = None):
        super().__init__(parent)
        if side not in {"left", "right"}:
            raise ValueError("GELLO 目标侧必须是 left 或 right")
        self.side = side
        self.side_label = "左臂" if side == "left" else "右臂"
        self.arm_config = arm_config
        self._arm_provider = arm_provider
        self._stop_event = threading.Event()
        self._commands: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._reader: ReadOnlyGello | None = None
        self._arm: UrArmAdapter | None = None
        self._calibration: ClutchCalibration | None = None
        self._mapper: IncrementalJointMapper | None = None
        self._lock_fd: int | None = None
        self._port_lock_fd: int | None = None
        self._teleop = False
        self._clutch = False
        self._wait_release = False
        self._pause_reason = ""
        self._hold_pending = False
        self._last_pause_log = 0.0
        self._healthy_since: float | None = None
        self._tracking_since: float | None = None
        self._last_read_ok = time.monotonic()
        self._retry_at = 0.0
        self._port = ""
        self._baudrate = 57600
        self._calibration_port = ""
        self._calibration_file = Path(os.environ.get(
            "XDG_STATE_HOME", str(Path.home() / ".local/state")
        )) / "ur-control" / f"gello-{side}.json"
        self._command_epoch = 0
        self._peer_pause = threading.Event()
        self._linked = False
        self._start_gates: tuple[threading.Event, ...] = ()
        self._gate_index = 0
        self._last_emit_at = 0.0
        self._last_target: list[float] | None = None
        self._settings: dict[str, Any] = {}
        self._pending_parameters: dict[str, Any] | None = None
        self._arm_state_lock = threading.Lock()
        self._dashboard_state: dict[str, Any] = {}
        self._ros_state: dict[str, Any] = {}
        self._state: dict[str, Any] = {
            "side": side,
            "connected": False,
            "configured": False,
            "configuring": False,
            "teleop": False,
            "clutch": False,
            "mode": "未连接",
            "positions_deg": None,
            "closed_positions_deg": None,
            "grip_deg": None,
            "port": "",
            "error": "",
            "starting": False,
            "paused": False,
            "reason": "",
            "pause_count": 0,
            "read_errors": 0,
            "loop_ms": 0.0,
            "tracking_error_deg": 0.0,
        }

    def submit(self, kind: str, **payload: Any) -> None:
        if kind == "update_parameters":
            with self._arm_state_lock:
                self._pending_parameters = {**copy.deepcopy(payload), "epoch": self._command_epoch}
            return
        if kind in {"read_only", "disconnect"}:
            self._command_epoch += 1
            while True:
                try:
                    self._commands.get_nowait()
                except queue.Empty:
                    break
        payload["epoch"] = self._command_epoch
        self._commands.put((kind, payload))

    def _apply_pending_parameters(self) -> None:
        with self._arm_state_lock:
            pending, self._pending_parameters = self._pending_parameters, None
        if (pending is None or pending["epoch"] != self._command_epoch
                or not self._teleop or self._mapper is None):
            return
        try:
            self._mapper.update_motion_parameters(pending["gains"], pending["max_speed_deg_s"])
        except (ValueError, TypeError, KeyError) as exc:
            self.log.emit(f"实时参数未应用，继续使用上一组：{exc}")
            return
        self._settings.update(gains=list(self._mapper.gains),
                              max_speed_deg_s=list(self._mapper.max_speeds_deg_s))
        self.log.emit(f"实时增益/速度已应用：{list(self._mapper.gains)} / {list(self._mapper.max_speeds_deg_s)} deg/s")

    def receive_dashboard(self, side: str, snapshot: object) -> None:
        """Direct Qt connection: only copies data, never touches widgets."""
        if side != self.side:
            return
        state = dict(snapshot)
        with self._arm_state_lock:
            # A single TCP timeout may use the last successful observation for
            # at most three seconds; explicit unsafe states replace it at once.
            if state.get("online") or not self._dashboard_state:
                self._dashboard_state = state

    def receive_peer_pause(self, side: str, reason: str) -> None:
        if side != self.side and self._linked:
            self._peer_pause.set()

    def update_arm_state(
        self, dashboard: dict[str, Any], ros: dict[str, Any]
    ) -> None:
        with self._arm_state_lock:
            self._dashboard_state = copy.deepcopy(dashboard)
            self._ros_state = copy.deepcopy(ros)

    def stop(self) -> None:
        self._stop_event.set()
        # Dynamixel SDK reads can block inside txRxPacket(); closing the
        # transport wakes that read so the thread can run its safe cleanup.
        reader = self._reader
        if reader is not None:
            try:
                reader.close()
            except Exception as exc:
                self.log.emit(f"{self.side_label} GELLO 关闭串口失败：{exc}")

    def _emit_state(self, **values: Any) -> None:
        important = any(self._state.get(key) != value for key, value in values.items()
                        if key in {"connected", "configured", "configuring", "teleop",
                                   "starting", "clutch", "paused", "mode", "error", "reason", "hold_warning"})
        self._state.update(values)
        now = time.monotonic()
        if not important and now - self._last_emit_at < 0.1:
            return
        self._last_emit_at = now
        self.state_updated.emit(self.side, copy.deepcopy(self._state))

    def _acquire_lock(self) -> None:
        if self._lock_fd is not None:
            return
        descriptor = os.open(
            f"/tmp/ur_{self.side}_gello_teleop.lock", os.O_CREAT | os.O_RDWR, 0o600
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(descriptor)
            raise RuntimeError(f"已有{self.side_label} GELLO 读取或遥操进程正在运行") from exc
        self._lock_fd = descriptor

    def _release_lock(self) -> None:
        if self._port_lock_fd is not None:
            os.close(self._port_lock_fd)
            self._port_lock_fd = None
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    def _acquire_port_lock(self, port: str) -> None:
        if self._port_lock_fd is not None:
            return
        physical_port = os.path.realpath(port)
        lock_name = Path(physical_port).name.replace("/", "_")
        descriptor = os.open(
            f"/tmp/ur_gello_port_{lock_name}.lock", os.O_CREAT | os.O_RDWR, 0o600
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(descriptor)
            raise RuntimeError(f"GELLO 串口 {physical_port} 已被另一控制页占用") from exc
        self._port_lock_fd = descriptor

    def _close_arm(self) -> None:
        if self._arm is not None:
            if self._arm_provider is None:
                self._arm.close()
            else:
                self._arm.release_stream_publisher()
        self._arm = None

    def _safe_hold(self, reason: str) -> None:
        if self._arm is None or not (self._clutch or self._hold_pending):
            return
        try:
            held = self._arm.hold_current_position(duration=0.15)
            self._hold_pending = False
            self._state["hold_warning"] = ""
            self.log.emit(
                f"{reason}；{self.side_label}保持 {[round(value, 2) for value in held]} deg"
            )
        except Exception as exc:
            warning = f"软件保持未确认：{exc}；检查 UR 状态，必要时使用物理急停。"
            if not self._hold_pending:
                self.log.emit(warning)
            self._hold_pending = True
            self._emit_state(hold_warning=warning)

    def _pause_teleop(self, reason: str, *, notify_peer: bool = True) -> None:
        """Keep calibration, reader and ROS client; discard all old motion."""
        changed = reason != self._pause_reason
        first = not self._pause_reason
        self._safe_hold(reason)
        self._clutch = False
        self._last_target = None
        self._tracking_since = None
        if self._mapper is not None:
            self._mapper.release()
        self._wait_release = True
        self._pause_reason = reason
        self._healthy_since = None
        if notify_peer and self._start_gates:
            self._start_gates[self._gate_index].clear()
        if first:
            self._state["pause_count"] += 1
        self._emit_state(
            paused=True, clutch=False, reason=reason,
            mode="暂停 · 等待恢复", target_deg=None,
            last_pause_reason=reason, sample_valid=False,
        )
        if changed and (first or time.monotonic() - self._last_pause_log >= 1.0):
            self._last_pause_log = time.monotonic()
            self.log.emit(f"遥操暂停：{reason}；标定保留，恢复后松开再握紧。")
        if first and notify_peer:
            self.paused.emit(self.side, reason)

    def _stop_teleop(self, reason: str = "遥操已停止") -> None:
        if self._start_gates:
            self._start_gates[self._gate_index].clear()
        if self._linked:
            self.paused.emit(self.side, reason)
        self._safe_hold(reason)
        if self._mapper is not None:
            self._mapper.release()
        self._mapper = None
        self._teleop = False
        self._clutch = False
        self._last_target = None
        self._pause_reason = ""
        self._wait_release = False
        self._linked = False
        self._start_gates = ()
        self._peer_pause.clear()
        self._close_arm()
        self._emit_state(teleop=False, clutch=False, starting=False, paused=False,
                         reason="", mode="只读", error="", target_deg=None, sample_valid=False)
        self.teleop_stopped.emit(self.side, not self._hold_pending)

    def _disconnect(self) -> None:
        self._stop_teleop("GELLO 断开")
        if self._reader is not None:
            self._reader.close()
        self._reader = None
        self._release_lock()
        self._port = ""
        self._emit_state(
            connected=False,
            configured=False,
            configuring=False,
            teleop=False,
            clutch=False,
            mode="未连接",
            positions_deg=None,
            grip_deg=None,
            port="",
            error="",
        )

    def _configure(self, port_value: str) -> None:
        epoch = self._command_epoch
        self._disconnect()
        self._calibration = None
        self._calibration_port = ""
        self._acquire_lock()
        try:
            port = resolve_gello_port(port_value)
            self._acquire_port_lock(port)
            reader = ReadOnlyGello(port)
            reader.open()
            self._reader = reader
            self._port = port
            diagnostics = reader.diagnostics()
            self._emit_state(
                connected=True,
                configured=False,
                configuring=True,
                mode="标定中",
                port=port,
                diagnostics=diagnostics,
                error="",
            )
            self.log.emit("GELLO 已连接。保持二指完全松开，正在采样松开位…")
            open_rad = sample_joint(reader, 6)
            self.log.emit("请在 6 秒内完全闭合二指并保持；将自动记录闭合位和六轴角度。")
            deadline = time.monotonic() + 6.0
            closed_rad = open_rad
            closed_positions: tuple[float, ...] | None = None
            max_travel = 0.0
            while time.monotonic() < deadline and not self._stop_event.is_set():
                if epoch != self._command_epoch:
                    raise RuntimeError("标定已取消")
                positions = reader.read_positions_rad()
                travel = abs(wrapped_delta(positions[6], open_rad))
                if travel > max_travel:
                    max_travel = travel
                    closed_rad = positions[6]
                    closed_positions = positions
                self._publish_positions(positions, mode="标定中")
                time.sleep(0.03)
            if closed_positions is None:
                raise RuntimeError("未读取到 GELLO 闭合位置")
            calibration = ClutchCalibration(open_rad=open_rad, closed_rad=closed_rad)
            self._calibration = calibration
            self._calibration_port = port
            closed_deg = [math.degrees(value) for value in closed_positions[:6]]
            self._emit_state(
                configured=True,
                configuring=False,
                mode="只读",
                closed_positions_deg=closed_deg,
                error="",
            )
            self._last_read_ok = time.monotonic()
            try:
                self._save_calibration()
            except OSError as exc:
                self.log.emit(f"标定已在内存保留，保存到磁盘失败：{exc}")
            self.log.emit(
                f"GELLO 一键标定完成：夹爪行程 {math.degrees(calibration.travel_rad):+.2f}°"
            )
        except Exception:
            if self._reader is None:
                self._release_lock()
            raise

    def _save_calibration(self) -> None:
        if self._calibration is None or "/serial/by-id/" not in self._calibration_port:
            return
        self._calibration_file.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1, "port": self._calibration_port,
            "open_rad": self._calibration.open_rad,
            "closed_rad": self._calibration.closed_rad,
            "closed_positions_deg": self._state.get("closed_positions_deg"),
        }
        temporary = ""
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=self._calibration_file.parent,
                                             delete=False, encoding="utf-8") as stream:
                temporary = stream.name
                json.dump(data, stream, allow_nan=False)
            os.replace(temporary, self._calibration_file)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    def _load_calibration(self, port: str) -> None:
        if "/serial/by-id/" not in port or not self._calibration_file.exists():
            return
        data = json.loads(self._calibration_file.read_text(encoding="utf-8"))
        if data.get("version") != 1 or data.get("port") != port:
            return
        self._calibration = ClutchCalibration(float(data["open_rad"]), float(data["closed_rad"]))
        self._calibration_port = port
        self._state["closed_positions_deg"] = data.get("closed_positions_deg")

    def _connect_saved(self, port_value: str) -> None:
        port = resolve_gello_port(port_value)
        if self._calibration is None or port != self._calibration_port:
            self._load_calibration(port)
        if self._calibration is None or port != self._calibration_port:
            raise RuntimeError("该设备没有本次会话标定，请先点击一键连接并标定")
        self._disconnect()
        self._acquire_lock()
        try:
            self._acquire_port_lock(port)
            self._port = port
            self._reader = ReadOnlyGello(port)
            self._reader.open()
            self._last_read_ok = time.monotonic()
            self._emit_state(connected=True, configured=True, port=port,
                             mode="只读", error="", reason="标定已恢复")
        except Exception:
            if self._reader is not None:
                self._reader.close()
            self._reader = None
            self._port = ""
            self._release_lock()
            raise

    def _connect_direct(self, port_value: str) -> None:
        """Connect read-only without asking the operator to repeat 6 s clutch setup."""

        port = resolve_gello_port(port_value)
        try:
            self._load_calibration(port)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self.log.emit(f"GELLO 本地标定文件不可用，改用设备默认值：{exc}")
            self._calibration = None
            self._calibration_port = ""
        if self._calibration is None or port != self._calibration_port:
            open_rad, closed_rad = DEFAULT_GELLO_CLUTCH[self.side]
            self._calibration = ClutchCalibration(open_rad=open_rad, closed_rad=closed_rad)
            self._calibration_port = port
            reason = "使用设备默认离合标定"
        else:
            reason = "已加载本地离合标定"
        self._disconnect()
        self._acquire_lock()
        try:
            self._acquire_port_lock(port)
            self._port = port
            self._reader = ReadOnlyGello(port)
            self._reader.open()
            self._last_read_ok = time.monotonic()
            self._emit_state(
                connected=True,
                configured=True,
                configuring=False,
                port=port,
                mode="只读",
                error="",
                reason=reason,
            )
            self.log.emit(f"GELLO 已直接连接（{reason}），无需 6 秒闭合标定。")
        except Exception:
            if self._reader is not None:
                self._reader.close()
            self._reader = None
            self._port = ""
            self._release_lock()
            raise

    def _start_teleop(self, payload: dict[str, Any]) -> None:
        if self._teleop:
            return
        epoch = payload.get("epoch", self._command_epoch)
        if self._reader is None or self._calibration is None:
            raise RuntimeError("请先完成 GELLO 一键连接与标定")
        mapper = IncrementalJointMapper(
            joint_signs=payload["joint_signs"],
            gains=payload["gains"],
            max_offsets_deg=payload["max_offsets_deg"],
            max_speed_deg_s=payload["max_speed_deg_s"],
            max_input_step_deg=15.0,
            absolute_limit_deg=float(self.arm_config.joint_limit_deg),
            smoothing_time_s=float(payload.get("smoothing_time_s", 0.08)),
        )
        arm = self._arm_provider() if self._arm_provider is not None else UrArmAdapter(self.arm_config)
        if arm is None:
            raise RuntimeError(f"{self.side_label} UR ROS 客户端尚未就绪")
        try:
            if self._arm_provider is None:
                arm.connect()
            state = arm.check_motion_ready(
                f"UI GELLO {self.side_label}遥操启动", require_steady=False
            )
            if not arm.trajectory_available(1.0):
                raise RuntimeError(f"轨迹控制器不可用：{self.arm_config.trajectory_action}")
            arm.prepare_stream_publisher()
        except Exception:
            if self._arm_provider is None:
                arm.close()
            else:
                arm.release_stream_publisher()
            raise
        if epoch != self._command_epoch or self._stop_event.is_set():
            if self._arm_provider is None:
                arm.close()
            else:
                arm.release_stream_publisher()
            return
        self._arm = arm
        with self._arm_state_lock:
            if not self._dashboard_state:
                self._dashboard_state = {**state, "online": True, "updated_at": time.time()}
        self._mapper = mapper
        self._settings = dict(payload)
        self._teleop = True
        self._clutch = False
        self._wait_release = True
        self._pause_reason = ""
        self._healthy_since = None
        self._tracking_since = None
        self._linked = bool(payload.get("linked"))
        self._start_gates = payload.get("start_gates", ())
        self._gate_index = int(payload.get("gate_index", 0))
        if self._start_gates:
            self._start_gates[self._gate_index].set()
        self._last_target = None
        self._emit_state(teleop=True, starting=False, paused=False, clutch=False,
                         mode="待机 · 请松开二指", reason="", error="", ur_state=state)
        self.log.emit("GELLO 遥操待机：闭合二指接合，松开二指保持并重新对齐。")

    def _handle_command(self, kind: str, payload: dict[str, Any]) -> None:
        if kind in {"configure", "connect_direct"}:
            self._connect_direct(str(payload.get("port", "auto")).strip() or "auto")
        elif kind == "calibrate":
            # Explicit maintenance-only path; the UI never asks operators to repeat it.
            self._configure(str(payload.get("port", "auto")).strip() or "auto")
        elif kind == "connect_saved":
            self._connect_saved(str(payload["port"]))
        elif kind == "start_teleop":
            self._emit_state(starting=True, mode="启动检查中")
            try:
                self._start_teleop(payload)
            finally:
                self._emit_state(starting=False)
        elif kind == "read_only":
            self._stop_teleop("切换到 GELLO 只读模式")
        elif kind == "disconnect":
            self._disconnect()
        else:
            raise ValueError(f"未知 GELLO 操作：{kind}")

    def _publish_positions(self, positions: tuple[float, ...], *, mode: str | None = None,
                           emit: bool = True) -> None:
        values: dict[str, Any] = {
            "positions_deg": [math.degrees(value) for value in positions[:6]],
            "grip_deg": math.degrees(positions[6]),
            "updated_at": time.time(),
            "sample_monotonic": time.monotonic(),
        }
        if mode is not None:
            values["mode"] = mode
        if emit:
            self._emit_state(**values)
        else:
            self._state.update(values)

    def _cached_arm_ready(self, *, require_steady: bool) -> dict[str, Any]:
        with self._arm_state_lock:
            dashboard = copy.deepcopy(self._dashboard_state)
            ros = copy.deepcopy(self._ros_state)
        now = time.time()
        if now - float(dashboard.get("updated_at", 0.0)) > 3.0:
            raise RuntimeError(f"{self.side_label} Dashboard 状态超过 3 秒未更新")
        if self._arm is not None:
            ros = self._arm.stream_state()
        elif now - float(ros.get("updated_at", 0.0)) > 2.0:
            raise RuntimeError(f"{self.side_label} ROS 状态超过 2 秒未更新")
        if not dashboard.get("online"):
            raise RuntimeError(f"{self.side_label} Dashboard 离线")
        if dashboard.get("mode") != "RUNNING":
            raise RuntimeError(f"{self.side_label} Robot Mode={dashboard.get('mode', '未知')}")
        if dashboard.get("safety") not in {"NORMAL", "REDUCED"}:
            raise RuntimeError(f"{self.side_label} Safety Mode={dashboard.get('safety', '未知')}")
        if dashboard.get("remote") is not True:
            raise RuntimeError(f"{self.side_label}不是 Remote Control")
        if self._arm is None and (not ros.get("driver_connected") or not ros.get("action_available")):
            raise RuntimeError(f"{self.side_label} Driver 或轨迹控制器不可用")
        if ros.get("program_running") is not True:
            raise RuntimeError(f"{self.side_label}外部控制程序未运行")
        if ros.get("reverse_connected") is False:
            raise RuntimeError(f"{self.side_label}UR reverse interface 已断开")
        scaling = float(ros.get("speed_scaling") or 0.0)
        if not math.isfinite(scaling) or scaling <= 0.001:
            raise RuntimeError(f"{self.side_label} Speed Scaling 为 0")
        if require_steady and ros.get("steady") is not True:
            raise RuntimeError(f"{self.side_label}尚未静止，拒绝接合 GELLO")
        joints = ros.get("joint_positions")
        if not isinstance(joints, list) or len(joints) != 6:
            raise RuntimeError(f"{self.side_label}关节反馈无效")
        if not all(math.isfinite(q) and abs(q) <= float(self.arm_config.joint_limit_deg) for q in joints):
            raise RuntimeError(f"{self.side_label}关节反馈无效或超出配置限位")
        return ros

    def _teleop_step(self, positions: tuple[float, ...], dt: float, now: float) -> None:
        if self._arm is None or self._mapper is None or self._calibration is None:
            raise RuntimeError("GELLO 遥操内部状态不完整")
        self._state["loop_ms"] = round(dt * 1000.0, 1)
        if len(positions) != 7 or not all(math.isfinite(q) for q in positions):
            raise RuntimeError("GELLO 七轴反馈包含无效数值")
        if self._peer_pause.is_set():
            self._peer_pause.clear()
            self._pause_teleop("另一侧暂停，双臂重新接合", notify_peer=False)
        if not math.isfinite(dt) or dt > 0.5:
            self._pause_teleop(f"控制周期中断 {dt * 1000:.0f} ms")
            return
        cached_state = self._cached_arm_ready(require_steady=False)
        self._state["ur_positions_deg"] = list(cached_state["joint_positions"])
        if self._hold_pending:
            self._safe_hold("反馈恢复，清除旧目标")
            if self._hold_pending:
                self._pause_teleop("等待软件保持确认")
                return
        if self._start_gates:
            self._start_gates[self._gate_index].set()
        if self._start_gates and not all(gate.is_set() for gate in self._start_gates):
            self._pause_teleop("等待另一侧就绪", notify_peer=False)
            return
        if self._pause_reason:
            if self._healthy_since is None:
                self._healthy_since = now
            if now - self._healthy_since < 0.3:
                return
            self._pause_reason = ""
            self._emit_state(paused=False, mode="已恢复 · 请松开二指", reason="松开后重新接合，不追赶旧目标")
        if self._wait_release:
            if self._calibration.ratio(positions[6]) > self._calibration.release_ratio:
                self._emit_state(mode="待机 · 请松开二指", clutch=False)
                return
            self._wait_release = False
            self._emit_state(mode="遥操待机", reason="", paused=False)
            return

        new_clutch = self._calibration.update(positions[6], self._clutch)
        error = 0.0
        if self._last_target is not None and self._clutch and new_clutch:
            error = max(abs(target - actual) for target, actual in zip(
                self._last_target, cached_state["joint_positions"]
            ))
            if error > float(self._settings.get("max_tracking_error_deg", 5.0)):
                if self._tracking_since is None:
                    self._tracking_since = now
                if now - self._tracking_since >= 0.75:
                    self._pause_teleop(f"UR 持续跟踪异常 {error:.2f}°")
                    return
                # Stop adding targets while feedback catches up. Release remains
                # responsive because the clutch is evaluated before this branch.
                self._emit_state(reason=f"等待 UR 跟上 · 偏差 {error:.2f}°",
                                 tracking_error_deg=error, sample_valid=False)
                return
            self._tracking_since = None

        if new_clutch and not self._clutch:
            self._tracking_since = None
            self._mapper.engage(positions[:6], cached_state["joint_positions"])
            self._last_target = list(cached_state["joint_positions"])
            self.log.emit("GELLO 二指闭合：已按当前 GELLO/UR 姿态对齐并接合")
        elif not new_clutch and self._clutch:
            self._tracking_since = None
            self._safe_hold("GELLO 二指松开")
            self._mapper.release()
            self._last_target = None

        self._clutch = new_clutch
        if self._clutch:
            scaling = min(1.0, float(cached_state["speed_scaling"]))
            horizon = float(self._settings.get("command_horizon_s", 0.10))
            # Match the short trajectory to each joint's speed, retaining a
            # margin below the tracking-error watchdog (4 degrees at default).
            leads = [min(max(1.0, speed * horizon),
                         float(self._settings.get("max_tracking_error_deg", 5.0)) * 0.8)
                     for speed in self._mapper.max_speeds_deg_s]
            target = self._mapper.update(
                positions[:6], max(min(dt, 0.1) * scaling, 1e-6),
                feedback_deg=cached_state["joint_positions"],
                max_lead_deg=leads,
                input_dt=max(dt, 1e-6),
            )
            self._arm.publish_joint_stream_target(
                target, duration=horizon,
            )
            self._last_target = target
        self._emit_state(
            teleop=True,
            clutch=self._clutch,
            mode="遥操接合" if self._clutch else "遥操待机",
            target_deg=self._last_target,
            tracking_error_deg=error, reason="", paused=False,
            sample_valid=self._clutch,
        )

    def _read_positions(self, now: float) -> tuple[float, ...] | None:
        """Retry the same stable device, preserving its calibration and session."""
        if not self._port or now < self._retry_at:
            return None
        try:
            if self._reader is None:
                self._reader = ReadOnlyGello(self._port, baudrate=self._baudrate)
                self._reader.open()
            positions = self._reader.read_positions_rad()
        except Exception as exc:
            self._state["read_errors"] += 1
            self._emit_state(sample_valid=False)
            if time.monotonic() - self._last_read_ok > 0.25:
                if self._teleop:
                    self._pause_teleop("GELLO 通信中断，正在重试")
                if self._reader is not None:
                    self._reader.close()
                self._reader = None
                self._retry_at = time.monotonic() + 1.0
                self._emit_state(connected=False, mode="连接恢复中", reason=str(exc),
                                 positions_deg=None, grip_deg=None)
            return None
        self._last_read_ok = time.monotonic()
        self._retry_at = 0.0
        self._emit_state(connected=True, configured=self._calibration is not None,
                         port=self._port, error="")
        if not self._teleop:
            self._emit_state(mode="只读", reason="")
        return positions

    def run(self) -> None:
        previous = time.monotonic()
        try:
            while not self._stop_event.is_set():
                try:
                    kind, payload = self._commands.get_nowait()
                except queue.Empty:
                    kind = ""
                    payload = {}
                if kind:
                    try:
                        self._handle_command(kind, payload)
                    except Exception as exc:
                        self._emit_state(
                            mode="只读" if self._reader is not None else "未连接",
                            teleop=False,
                            clutch=False,
                            configuring=False,
                            starting=False,
                            error=str(exc),
                        )
                        self.failed.emit(self.side, str(exc))
                    previous = time.monotonic()

                if not self._port:
                    self._stop_event.wait(0.05)
                    previous = time.monotonic()
                    continue
                started = time.monotonic()
                positions = self._read_positions(started)
                if positions is None:
                    self._stop_event.wait(0.02)
                    continue
                now = time.monotonic()
                dt = now - previous
                previous = now
                self._publish_positions(positions, emit=not self._teleop)
                if self._teleop:
                    try:
                        self._apply_pending_parameters()
                        self._teleop_step(positions, dt, now)
                    except Exception as exc:
                        self._pause_teleop(str(exc))
                    self._emit_state()
                elapsed = time.monotonic() - started
                self._stop_event.wait(max(0.0, 1.0 / float(self._settings.get("rate_hz", 30.0)) - elapsed))
        finally:
            self._disconnect()


class DriverManager(QObject):
    log = pyqtSignal(str)
    state_changed = pyqtSignal(str)

    def __init__(self, project_root: str | Path, parent: QObject | None = None):
        super().__init__(parent)
        self.project_root = Path(project_root).resolve()
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(self.project_root))
        self.process.setProcessChannelMode(QProcess.SeparateChannels)
        self.process.readyReadStandardOutput.connect(self._stdout)
        self.process.readyReadStandardError.connect(self._stderr)
        self.process.started.connect(self._started)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self._process_group_id = 0
        self.managed_sides: tuple[str, ...] = ()

    def is_running(self) -> bool:
        return self.process.state() != QProcess.NotRunning

    def has_managed_process_group(self) -> bool:
        """Whether this UI still owns a launch process group to clean up."""
        return self._process_group_id > 1

    def _signal_process_group(self, sig: signal.Signals) -> bool:
        process_group = self._process_group_id
        if process_group <= 1:
            return False
        try:
            os.killpg(process_group, sig)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def start(self, sides: tuple[str, ...] = ("left", "right")) -> None:
        if self.is_running():
            raise RuntimeError("UI 管理的 UR Driver 已经在运行")
        selected = tuple(side for side in ("left", "right") if side in sides)
        if not selected:
            raise ValueError("至少选择一台机械臂")
        script = self.project_root / "start_dual_ur_driver.sh"
        self.state_changed.emit("STARTING")
        # Give the launch and all of its children a dedicated process group so
        # closing the UI cannot orphan half of a dual-driver stack.
        self._process_group_id = 0
        self.managed_sides = selected
        arguments = [
            str(script),
            f"enable_left:={'true' if 'left' in selected else 'false'}",
            f"enable_right:={'true' if 'right' in selected else 'false'}",
        ]
        self.process.start("/usr/bin/setsid", arguments)

    def stop(self) -> None:
        if not self.is_running() and not self.has_managed_process_group():
            self.state_changed.emit("STOPPED")
            return
        self.state_changed.emit("STOPPING")
        if not self._signal_process_group(signal.SIGINT) and self.is_running():
            self.process.terminate()

    def kill(self) -> None:
        if self._signal_process_group(signal.SIGKILL):
            return
        if self.is_running():
            self.process.kill()

    def _started(self) -> None:
        self._process_group_id = int(self.process.processId())
        self.state_changed.emit("RUNNING")

    def _error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.FailedToStart:
            self.managed_sides = ()
            self.log.emit(f"Driver 进程无法启动：{self.process.errorString()}")
            self.state_changed.emit("ERROR")

    def _stdout(self) -> None:
        text = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in text.splitlines():
            if self._is_useful_process_line(line):
                self.log.emit(f"Driver | {line}")

    def _stderr(self) -> None:
        text = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        for line in text.splitlines():
            if self._is_useful_process_line(line):
                self.log.emit(f"Driver ! {line}")

    @staticmethod
    def _is_useful_process_line(line: str) -> bool:
        value = line.strip().lower()
        return bool(value) and any(
            word in value
            for word in (
                "error", "fatal", "warn", "failed", "starting", "connected",
                "reverse interface", "controller", "exited", "exit_code",
            )
        )

    def _finished(self, code: int, _status: QProcess.ExitStatus) -> None:
        self.log.emit(f"Driver 进程已退出，exit_code={code}")
        # Keep the process-group id until explicit shutdown cleanup.  ros2
        # launch can exit while child nodes still hold the driver lock.
        if code != 0:
            self._signal_process_group(signal.SIGTERM)
        self.managed_sides = ()
        self.state_changed.emit("STOPPED" if code == 0 else "ERROR")

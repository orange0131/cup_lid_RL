"""通过 ROS2 话题控制 O30 灵巧手的 Python 客户端。

此类不直接打开 CANFD。CAN 由 linker_hand_o30_ros2_sdk 节点独占，客户端只
发布控制命令并订阅状态反馈。
"""

from __future__ import annotations

import threading
import time
import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence


@dataclass(frozen=True)
class HandState:
    positions: List[float]
    velocity: List[float]
    effort: List[float]
    received_at: float


class RosHandClient:
    JOINT_COUNT = 20

    def __init__(self, config: Any):
        self.config = config
        self.node = None
        self.publisher = None
        self._rclpy = None
        self._executor = None
        self._JointState = None
        self._spin_thread: Optional[threading.Thread] = None
        self._state: Optional[HandState] = None
        self._state_lock = threading.Lock()
        self._owns_context = False

    @property
    def command_topic(self) -> str:
        return f"/cb_{self.config.side}_hand_control_cmd"

    @property
    def state_topic(self) -> str:
        return f"/cb_{self.config.side}_hand_state"

    @property
    def info_topic(self) -> str:
        return f"/cb_{self.config.side}_hand_info"

    def connect(self, *, read_only: bool = False) -> None:
        if self.node is not None:
            return
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from sensor_msgs.msg import JointState
            from std_msgs.msg import String
        except ImportError as exc:
            raise RuntimeError("当前 Python 环境未加载 ROS2 Jazzy，请先 source /opt/ros/jazzy/setup.bash") from exc
        self._rclpy = rclpy
        self._JointState = JointState
        if not rclpy.ok():
            rclpy.init(args=None)
            self._owns_context = True
        node_name = self.config.node_name or f"right_hand_client_{id(self) % 10000}"
        self.node = rclpy.create_node(node_name)
        if not read_only:
            self.publisher = self.node.create_publisher(JointState, self.command_topic, 10)
        self.node.create_subscription(JointState, self.state_topic, self._state_callback, 10)
        self.node.create_subscription(String, self.info_topic, self._info_callback, 10)
        self._executor = SingleThreadedExecutor(context=rclpy.get_default_context())
        self._executor.add_node(self.node)
        self._spin_thread = threading.Thread(target=self._executor.spin, name=f"{node_name}_spin", daemon=True)
        self._spin_thread.start()

    def _state_callback(self, msg: Any) -> None:
        positions = [float(x) for x in msg.position]
        if len(positions) != self.JOINT_COUNT:
            return
        with self._state_lock:
            self._state = HandState(
                positions=positions,
                velocity=[float(x) for x in msg.velocity],
                effort=[float(x) for x in msg.effort],
                received_at=time.monotonic(),
            )

    def _info_callback(self, _msg: Any) -> None:
        # 预留：后续可解析设备故障和在线状态。
        return

    def get_state(self) -> Optional[HandState]:
        with self._state_lock:
            return self._state

    def is_ready(self) -> bool:
        state = self.get_state()
        return state is not None and time.monotonic() - state.received_at <= float(self.config.state_timeout)

    def wait_ready(self, timeout: float = 10.0) -> HandState:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.get_state()
            if state is not None and time.monotonic() - state.received_at <= float(self.config.state_timeout):
                return state
            time.sleep(0.05)
        hand_label = "左手" if self.config.side == "left" else "右手"
        raise TimeoutError(f"等待{hand_label} ROS2 状态超时：未收到 {self.state_topic}")

    def _validate_position(self, positions: Sequence[float]) -> List[float]:
        values = [float(x) for x in positions]
        if len(values) != self.JOINT_COUNT:
            raise ValueError(f"O30 目标位置必须有 20 个值，实际 {len(values)}")
        if any(not math.isfinite(x) or x < 0 or x > 255 for x in values):
            raise ValueError("O30 目标位置必须是 0~255 范围内的有限数值")
        return values

    @staticmethod
    def _print_position_diagnostic(target: Sequence[float], state: Optional[HandState], prefix: str, feedback_delta: Optional[float] = None, stable_for: Optional[float] = None) -> None:
        """打印目标位置与最后一次反馈位置，便于现场判断超时原因。"""
        target_values = [float(x) for x in target]
        if state is None:
            print(f"[灵巧手诊断] {prefix}：尚未收到有效的 20 关节状态反馈", flush=True)
            print(f"[灵巧手诊断] 目标位置: {target_values}", flush=True)
            return
        errors = [actual - desired for actual, desired in zip(state.positions, target_values)]
        max_error = max((abs(error) for error in errors), default=0.0)
        print(f"[灵巧手诊断] {prefix}", flush=True)
        print(f"[灵巧手诊断] 目标位置: {[round(value, 3) for value in target_values]}", flush=True)
        print(f"[灵巧手诊断] 实际位置: {[round(value, 3) for value in state.positions]}", flush=True)
        print(f"[灵巧手诊断] 位置误差: {[round(error, 3) for error in errors]}", flush=True)
        print(f"[灵巧手诊断] 最大绝对误差: {max_error:.3f}", flush=True)
        if feedback_delta is not None:
            print(f"[灵巧手诊断] 本次反馈最大变化量: {feedback_delta:.3f}", flush=True)
        if stable_for is not None:
            print(f"[灵巧手诊断] 连续稳定时间: {stable_for:.3f} 秒", flush=True)

    def move_position(self, positions: Sequence[float], wait: bool = False, tolerance: float = 8.0, timeout: float = 10.0, settle_time: float = 0.5, stability_delta: float = 1.0, *, cancel_event: threading.Event | None = None) -> None:
        if self.node is None or self.publisher is None:
            raise RuntimeError("灵巧手 ROS2 客户端未连接")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("手单点测试已取消")
        state = self.wait_ready(timeout=min(timeout, 3.0))
        values = self._validate_position(positions)
        last_sent = self._validate_position(state.positions)

        def publish(point):
            msg = self._JointState()
            msg.position = list(point)
            msg.velocity = [200.0] * self.JOINT_COUNT
            msg.effort = [0.0] * self.JOINT_COUNT
            self.publisher.publish(msg)

        def check_cancel():
            if cancel_event is not None and cancel_event.is_set():
                latest = self.get_state()
                hold = last_sent
                if latest is not None and time.monotonic() - latest.received_at <= self.config.state_timeout:
                    hold = self._validate_position(latest.positions)
                publish(hold)
                raise RuntimeError("手测试已停止，保持最近姿态")

        check_cancel()
        publish(values)
        last_sent = values
        if wait:
            if settle_time <= 0 or stability_delta < 0:
                raise ValueError("settle_time 必须大于 0，stability_delta 不能为负数")
            deadline = time.monotonic() + timeout
            last_state: Optional[HandState] = self.get_state()
            previous_positions: Optional[List[float]] = None
            previous_received_at: Optional[float] = None
            stable_since: Optional[float] = None
            last_delta: Optional[float] = None
            last_report = 0.0
            command_time = time.monotonic()
            while time.monotonic() < deadline:
                check_cancel()
                state = self.get_state()
                if state is not None:
                    last_state = state
                    # 只有发送命令之后收到的新反馈才参与稳定判定。
                    # 只有命令发送后、且时间戳发生变化的新反馈才参与判定。
                    if state.received_at >= command_time and state.received_at != previous_received_at:
                        if previous_positions is not None:
                            last_delta = max(abs(a - b) for a, b in zip(state.positions, previous_positions))
                            if last_delta <= stability_delta:
                                stable_since = stable_since or time.monotonic()
                            else:
                                stable_since = None
                        previous_positions = list(state.positions)
                        previous_received_at = state.received_at
                        now = time.monotonic()
                        stable_for = now - stable_since if stable_since is not None else 0.0
                        if stable_since is not None and stable_for >= settle_time:
                            self._print_position_diagnostic(
                                values,
                                state,
                                "反馈已连续稳定（仅表示停止变化，不代表数值已到目标）",
                                last_delta,
                                stable_for,
                            )
                            return
                        if now - last_report >= 0.5:
                            self._print_position_diagnostic(values, state, "持续读取反馈", last_delta, stable_for)
                            last_report = now
                time.sleep(0.05)
            stable_for = time.monotonic() - stable_since if stable_since is not None else 0.0
            self._print_position_diagnostic(values, last_state, "等待反馈稳定超时", last_delta, stable_for)
            raise TimeoutError("等待灵巧手到达目标位置超时")
        self._print_position_diagnostic(values, self.get_state(), "已发送目标位置（不等待到位）")

    def open(self, wait: bool = True, timeout: float = 10.0, settle_time: float = 0.5, stability_delta: float = 1.0) -> None:
        self.move_position([33, 23, 96, 176, 212, 162, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], wait=wait, timeout=timeout, settle_time=settle_time, stability_delta=stability_delta)

    def close(self, wait: bool = True, timeout: float = 10.0, settle_time: float = 0.5, stability_delta: float = 1.0) -> None:
        self.move_position([80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80], wait=wait, timeout=timeout, settle_time=settle_time, stability_delta=stability_delta)

    def disconnect(self) -> None:
        if self.node is not None:
            if self._executor is not None:
                self._executor.remove_node(self.node)
                self._executor.shutdown()
            if self._spin_thread is not None and self._spin_thread.is_alive():
                self._spin_thread.join(timeout=2.0)
            self.node.destroy_node()
            self.node = None
            self.publisher = None
            self._executor = None
        if self._owns_context and self._rclpy is not None and self._rclpy.ok():
            self._rclpy.shutdown()
        self._spin_thread = None

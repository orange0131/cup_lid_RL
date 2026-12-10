"""Universal Robots ROS 2 状态与关节轨迹适配器。

机械臂状态来自官方 ``ur_robot_driver`` 发布的 ``/joint_states``，关节运动
通过 ``scaled_joint_trajectory_controller/follow_joint_trajectory`` action 发送。
Dashboard 29999 端口只用于读取/改变电源及 PolyScope 程序状态。
"""

from __future__ import annotations

import math
import socket
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Sequence


UR_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
SAFE_MODES = {"NORMAL", "REDUCED"}
SMOOTH_TIME_SCALE = 0.5


class UrArmAdapter:
    """把官方 UR ROS 2 Driver 封装成项目所需的统一机械臂接口。"""

    def __init__(self, config: Any):
        self.config = config
        self.node = None
        self._rclpy = None
        self._executor = None
        self._action_client = None
        self._trajectory_publisher = None
        self._resend_program_client = None
        self._speed_slider_client = None
        self._driver_identity_client = None
        self._FollowJointTrajectory = None
        self._JointTrajectory = None
        self._JointTrajectoryPoint = None
        self._Trigger = None
        self._spin_thread: Optional[threading.Thread] = None
        self._context = None
        self._state_lock = threading.Lock()
        self._joint_positions_rad: Optional[List[float]] = None
        self._joint_velocities_rad_s: Optional[List[float]] = None
        self._state_received_at: Optional[float] = None
        self._robot_program_running: Optional[bool] = None
        self._speed_scaling: Optional[float] = None
        self._speed_scaling_at: Optional[float] = None
        self._dashboard_state: Optional[tuple[str, str, bool]] = None
        self._dashboard_state_at: Optional[float] = None
        self._active_goal_lock = threading.Lock()
        self._active_goal_handle = None

    @property
    def joint_names(self) -> List[str]:
        prefix = str(self.config.joint_prefix)
        return [f"{prefix}{name}" for name in UR_JOINT_NAMES]

    def _dashboard(self, command: str) -> str:
        timeout = float(self.config.dashboard_timeout)
        try:
            with socket.create_connection(
                (self.config.ip, int(self.config.dashboard_port)), timeout=timeout
            ) as connection:
                connection.settimeout(timeout)
                stream = connection.makefile("rwb", buffering=0)
                banner = stream.readline().decode("utf-8", errors="replace").strip()
                if "Universal Robots Dashboard Server" not in banner:
                    raise RuntimeError(f"Dashboard 握手异常：{banner!r}")
                stream.write(f"{command}\n".encode("ascii"))
                response = stream.readline().decode("utf-8", errors="replace").strip()
        except OSError as exc:
            raise RuntimeError(
                f"无法连接 UR Dashboard {self.config.ip}:{self.config.dashboard_port}：{exc}"
            ) from exc
        if not response:
            raise RuntimeError(f"Dashboard 命令 {command!r} 未返回结果")
        return response

    @staticmethod
    def _mode_value(response: str, label: str) -> str:
        if ":" not in response:
            raise RuntimeError(f"无法解析 {label}：{response!r}")
        return response.split(":", 1)[1].strip().upper()

    @staticmethod
    def _bool_value(response: str, label: str) -> bool:
        value = response.split(":", 1)[-1].strip().lower()
        if value in {"true", "yes", "1"}:
            return True
        if value in {"false", "no", "0"}:
            return False
        raise RuntimeError(f"无法解析 {label}：{response!r}")

    def connect(self, *, read_only: bool = False, stream_publisher: bool = True) -> None:
        if self.node is not None:
            return
        try:
            import rclpy
            from control_msgs.action import FollowJointTrajectory
            from rclpy.action import ActionClient
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import JointState
            from std_msgs.msg import Bool, Float64
            from std_srvs.srv import Trigger
            from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        except ImportError as exc:
            raise RuntimeError(
                "缺少 UR ROS 2 Driver 运行依赖；请先 source setup_env.sh，"
                "并安装 ros-jazzy-ur-robot-driver"
            ) from exc

        self._dashboard("robotmode")
        self._rclpy = rclpy
        self._FollowJointTrajectory = FollowJointTrajectory
        self._JointTrajectory = JointTrajectory
        self._JointTrajectoryPoint = JointTrajectoryPoint
        self._Trigger = Trigger
        # Each adapter owns a private ROS context.  The future UI can therefore
        # keep both arm clients alive and close either one independently.
        from rclpy.context import Context

        self._context = Context()
        rclpy.init(args=None, context=self._context)
        node_name = self.config.node_name or f"ur_arm_client_{id(self) % 10000}"
        self.node = rclpy.create_node(node_name, context=self._context)
        self.node.create_subscription(
            JointState, self.config.joint_state_topic, self._joint_state_callback, 20
        )
        latched_status_qos = QoSProfile(depth=1)
        latched_status_qos.reliability = ReliabilityPolicy.RELIABLE
        latched_status_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.node.create_subscription(
            Bool,
            self.config.robot_program_running_topic,
            self._program_running_callback,
            latched_status_qos,
        )
        self.node.create_subscription(
            Float64,
            self.config.speed_scaling_topic,
            self._speed_scaling_callback,
            latched_status_qos,
        )
        if not read_only:
            self._action_client = ActionClient(
                self.node, FollowJointTrajectory, self.config.trajectory_action
            )
            if stream_publisher:
                self._create_stream_publisher()
            self._resend_program_client = self.node.create_client(
                Trigger, self.config.resend_robot_program_service
            )
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self.node)
        self._spin_thread = threading.Thread(
            target=self._executor.spin, name=f"{node_name}_spin", daemon=True
        )
        self._spin_thread.start()
        try:
            self._verify_driver_robot_ip()
        except Exception:
            self.close()
            raise

    def _verify_driver_robot_ip(self, *, require_service: bool = False) -> None:
        """拒绝把一台 UR 的 Dashboard 配置与另一台 Driver 混用。"""
        from rcl_interfaces.srv import GetParameters

        # Reuse one read-only endpoint; repeated checks must not grow the ROS graph.
        if self._driver_identity_client is None:
            self._driver_identity_client = self.node.create_client(
                GetParameters, f'{self.config.dashboard_client_node}/get_parameters'
            )
        if not self._driver_identity_client.wait_for_service(timeout_sec=2.0):
            if require_service:
                raise RuntimeError(
                    f"UR Driver 身份服务不可用：{self.config.dashboard_client_node}"
                )
            return
        future = self._driver_identity_client.call_async(GetParameters.Request(names=["robot_ip"]))
        response = self._wait_future(future, 2.0, "读取 UR Driver robot_ip")
        if response is None or not response.values:
            return
        driver_ip = str(response.values[0].string_value).strip()
        configured_ip = str(self.config.ip).strip()
        if driver_ip and driver_ip != configured_ip:
            raise RuntimeError(
                "UR 配置与当前 ROS Driver 身份不一致："
                f"配置 IP={configured_ip}，Driver IP={driver_ip}。"
                "请检查 start_dual_ur_driver.sh 的左右 IP 与 YAML 配置。"
            )

    def verify_driver_identity(self) -> None:
        """Require the namespaced Driver and verify that its IP matches config."""
        if self.node is None:
            raise RuntimeError("UR ROS 2 客户端未连接")
        self._verify_driver_robot_ip(require_service=True)

    def trajectory_available(self, timeout: float = 0.0) -> bool:
        return bool(
            self._action_client is not None
            and self._action_client.wait_for_server(timeout_sec=max(0.0, float(timeout)))
        )

    def close(self) -> None:
        if self.node is not None:
            if self._executor is not None:
                self._executor.remove_node(self.node)
                self._executor.shutdown()
            if self._spin_thread is not None and self._spin_thread.is_alive():
                self._spin_thread.join(timeout=2.0)
            self.node.destroy_node()
        self.node = None
        self._action_client = None
        self._trajectory_publisher = None
        self._resend_program_client = None
        self._speed_slider_client = None
        self._driver_identity_client = None
        self._executor = None
        self._spin_thread = None
        if (
            self._context is not None
            and self._rclpy is not None
            and self._rclpy.ok(context=self._context)
        ):
            self._rclpy.shutdown(context=self._context)
        self._context = None

    def _joint_state_callback(self, message: Any) -> None:
        indices = {name: index for index, name in enumerate(message.name)}
        if not all(name in indices for name in self.joint_names):
            return
        positions = [float(message.position[indices[name]]) for name in self.joint_names]
        if len(message.velocity) == len(message.name):
            velocities = [float(message.velocity[indices[name]]) for name in self.joint_names]
        else:
            velocities = [float("nan")] * 6
        if not all(math.isfinite(value) for value in positions):
            return
        with self._state_lock:
            self._joint_positions_rad = positions
            self._joint_velocities_rad_s = velocities
            self._state_received_at = time.monotonic()

    def _program_running_callback(self, message: Any) -> None:
        with self._state_lock:
            self._robot_program_running = bool(message.data)

    def _speed_scaling_callback(self, message: Any) -> None:
        with self._state_lock:
            # UR's broadcaster publishes percent; internal consumers and the slider service use fractions.
            self._speed_scaling = float(message.data) / 100.0
            self._speed_scaling_at = time.monotonic()

    def _joint_snapshot(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        timeout_value = float(self.config.state_timeout if timeout is None else timeout)
        deadline = time.monotonic() + timeout_value
        while True:
            with self._state_lock:
                positions = (
                    None if self._joint_positions_rad is None else list(self._joint_positions_rad)
                )
                velocities = (
                    None
                    if self._joint_velocities_rad_s is None
                    else list(self._joint_velocities_rad_s)
                )
                received_at = self._state_received_at
            if (
                positions is not None
                and received_at is not None
                and time.monotonic() - received_at <= float(self.config.state_timeout)
            ):
                finite_velocities = velocities is not None and all(
                    math.isfinite(value) for value in velocities
                )
                steady = bool(
                    finite_velocities
                    and max(abs(value) for value in velocities or [0.0])
                    <= float(self.config.steady_velocity_rad_s)
                )
                return {
                    "joint_positions": [math.degrees(value) for value in positions],
                    "joint_positions_rad": positions,
                    "joint_velocities_rad_s": velocities,
                    "steady": steady,
                    "feedback_age_s": time.monotonic() - received_at,
                }
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        raise TimeoutError(
            f"等待 UR 关节状态超时：未收到 {self.config.joint_state_topic}；"
            "请确认所选 Driver 正常运行；反馈读取支持 Local，运动执行才要求 Remote"
        )

    def stream_state(self, *, max_age: float = 0.5) -> Dict[str, Any]:
        """Nonblocking ROS feedback for streaming; no Dashboard round trips."""
        joints = self._joint_snapshot(timeout=0.0)
        if joints["feedback_age_s"] > max_age:
            raise TimeoutError(f"UR 关节反馈过期 {joints['feedback_age_s']:.2f} s")
        with self._state_lock:
            running = self._robot_program_running
            scaling = self._speed_scaling
            scaling_at = self._speed_scaling_at
        return {
            **joints,
            "program_running": running,
            "speed_scaling": scaling,
            "reverse_connected": self._reverse_connected(),
            "speed_scaling_age_s": None if scaling_at is None else time.monotonic() - scaling_at,
            "limits": all(abs(q) <= float(self.config.joint_limit_deg)
                          for q in joints["joint_positions"]),
        }

    def _reverse_connected(self) -> Optional[bool]:
        port = getattr(self.config, "reverse_port", None)
        if port is None:
            return None
        peer = socket.inet_aton(self.config.ip)[::-1].hex().upper() + ":"
        local = f":{int(port):04X}"
        with open("/proc/net/tcp", encoding="ascii") as stream:
            next(stream)
            return any(
                (fields := line.split())[3] == "01"
                and fields[1].endswith(local)
                and fields[2].startswith(peer)
                for line in stream
            )

    def set_speed_slider_fraction(self, fraction: float, *,
                                  cancel_event: threading.Event | None = None) -> float:
        """Set the actual UR slider, then require fresh, stable effective-speed feedback."""
        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("速度比例必须是 (0, 1] 内的有限数值")
        if self.node is None or self._action_client is None:
            raise RuntimeError("速度切换需要已连接的可执行 UR 客户端")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("速度切换已取消")
        self.check_motion_ready("切换 UR 速度")
        from ur_msgs.srv import SetSpeedSliderFraction

        service = self.config.resend_robot_program_service.rsplit('/', 1)[0] + '/set_speed_slider'
        if self._speed_slider_client is None:
            self._speed_slider_client = self.node.create_client(SetSpeedSliderFraction, service)
        client = self._speed_slider_client
        if not client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f"UR 速度服务不可用：{service}")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("速度切换已取消")
        request = SetSpeedSliderFraction.Request()
        request.speed_slider_fraction = float(fraction)
        response = self._wait_future(client.call_async(request), 3.0, "UR 速度设置", cancel_event)
        if response is None or not response.success:
            raise RuntimeError(f"UR 拒绝速度设置 {fraction:.0%}：{service}")
        accepted_at = time.monotonic()
        deadline, stable_since, actual = accepted_at + 3.0, None, None
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("等待速度反馈已取消")
            with self._state_lock:
                actual, received_at = self._speed_scaling, self._speed_scaling_at
            now = time.monotonic()
            # Safety scaling may lower the effective speed further; never try to override it.
            if (received_at is not None and received_at >= accepted_at and now - received_at <= .5
                    and actual is not None and math.isfinite(actual) and 0 < actual <= fraction + .005):
                stable_since = now if stable_since is None else stable_since
                if now - stable_since >= .2:
                    return actual
            else:
                stable_since = None
            time.sleep(.02)
        raise TimeoutError(f"UR 速度 {fraction:.0%} 未收到稳定的新反馈，当前反馈 {actual!r}")

    def capture_joint_position(self) -> Dict[str, Any]:
        """Read a teaching point in Local or Remote, without a ROS Driver.

        UR Secondary read-only interface (30012), Robot State / Joint Data:
        https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/primary-secondary-guide.html
        No URScript or motion command is sent on this connection.
        """
        mode = self._mode_value(self._dashboard("robotmode"), "robotmode")
        safety = self._mode_value(self._dashboard("safetymode"), "safetymode")
        deadline = time.monotonic() + float(self.config.state_timeout)
        with socket.create_connection(
            (self.config.ip, 30012), timeout=float(self.config.state_timeout)
        ) as connection:
            def receive(size: int) -> bytes:
                data = bytearray()
                while len(data) < size:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("读取示教关节角超时：请检查 UR 只读接口 30012")
                    connection.settimeout(remaining)
                    chunk = connection.recv(size - len(data))
                    if not chunk:
                        raise ConnectionError("UR 只读接口在完整关节反馈到达前断开")
                    data.extend(chunk)
                return bytes(data)

            while time.monotonic() < deadline:
                size, kind = struct.unpack("!IB", receive(5))
                if not 5 <= size <= 65536:
                    raise ValueError("UR 只读反馈报文长度异常")
                packet = receive(size - 5)
                if kind != 16:  # Ignore version and other non-state messages.
                    continue
                offset = 0
                while offset < len(packet):
                    if len(packet) - offset < 5:
                        raise ValueError("UR 状态子包头不完整")
                    length, subtype = struct.unpack_from("!IB", packet, offset)
                    if length < 5 or offset + length > len(packet):
                        raise ValueError("UR 状态子包长度异常")
                    if subtype == 1:
                        # Six records: q_actual, q_target, qd_actual,
                        # I_actual, V_actual, T_motor, reserved, jointMode.
                        record = struct.Struct("!dddffffB")
                        if length != 5 + 6 * record.size:
                            raise ValueError("不支持的 UR Joint Data 格式，未记录示教点")
                        joints = [record.unpack_from(packet, offset + 5 + i * record.size)
                                  for i in range(6)]
                        positions = [math.degrees(joint[0]) for joint in joints]
                        velocities = [joint[2] for joint in joints]
                        if not all(math.isfinite(q) and abs(q) <= self.config.joint_limit_deg
                                   for q in positions) or not all(math.isfinite(v) for v in velocities):
                            raise ValueError("UR 关节反馈无效或超出限位，未记录示教点")
                        if max(abs(v) for v in velocities) > self.config.steady_velocity_rad_s:
                            raise RuntimeError("机械臂尚未静止，请松开 Freedrive 并停稳后再捕获")
                        return {"joints": positions, "captured_at": time.time(),
                                "mode": mode, "safety": safety}
                    offset += length
        raise TimeoutError("未收到 UR Joint Data，未记录示教点")

    def status(
        self, action: str = "状态读取", dashboard_cache_seconds: float = 0.0
    ) -> Dict[str, Any]:
        if self.node is None:
            raise RuntimeError(f"{action}前检查失败：UR ROS 2 客户端未连接")
        joints = self._joint_snapshot()
        now = time.monotonic()
        use_cache = (
            dashboard_cache_seconds > 0
            and self._dashboard_state is not None
            and self._dashboard_state_at is not None
            and now - self._dashboard_state_at <= dashboard_cache_seconds
        )
        if use_cache:
            mode, safety, remote = self._dashboard_state
        else:
            mode = self._mode_value(self._dashboard("robotmode"), "robotmode")
            safety = self._mode_value(self._dashboard("safetymode"), "safetymode")
            remote = self._bool_value(
                self._dashboard("is in remote control"), "is in remote control"
            )
            self._dashboard_state = (mode, safety, remote)
            self._dashboard_state_at = now
        with self._state_lock:
            program_running = self._robot_program_running
            speed_scaling = self._speed_scaling
        limit = float(self.config.joint_limit_deg)
        return {
            "mode": mode,
            "safety": safety,
            "remote": remote,
            "program_running": program_running,
            "speed_scaling": speed_scaling,
            "power": mode not in {"POWER_OFF", "BOOTING", "NO_CONTROLLER", "DISCONNECTED"},
            "steady": joints["steady"],
            "limits": all(abs(value) <= limit for value in joints["joint_positions"]),
            **joints,
        }

    @property
    def trajectory_command_topic(self) -> str:
        """Return the command topic belonging to the configured trajectory action."""
        suffix = "/follow_joint_trajectory"
        action = str(self.config.trajectory_action).rstrip("/")
        if not action.endswith(suffix):
            raise ValueError(
                "trajectory_action 必须以 /follow_joint_trajectory 结尾，"
                "才能推导流式 joint_trajectory topic"
            )
        return action[: -len(suffix)] + "/joint_trajectory"

    def check_motion_ready(
        self,
        action: str = "运动",
        *,
        require_steady: bool = True,
        verify_identity: bool = True,
        dashboard_cache_seconds: float = 0.0,
    ) -> Dict[str, Any]:
        if verify_identity:
            self.verify_driver_identity()
        value = self.status(action, dashboard_cache_seconds=dashboard_cache_seconds)
        status_deadline = time.monotonic() + 1.0
        while (
            value["program_running"] is None or value["speed_scaling"] is None
        ) and time.monotonic() < status_deadline:
            time.sleep(0.05)
            value = self.status(action, dashboard_cache_seconds=1.0)
        if value["mode"] != "RUNNING":
            raise RuntimeError(f"{action}前检查失败：UR 模式不是 RUNNING：{value}")
        if value["safety"] not in SAFE_MODES:
            raise RuntimeError(f"{action}前检查失败：UR 安全模式不允许运动：{value}")
        if not value["remote"]:
            raise RuntimeError(f"{action}前检查失败：UR 示教器不是 Remote Control：{value}")
        if value["program_running"] is not True:
            raise RuntimeError(
                f"{action}前检查失败：UR 外部控制程序未运行；"
                "请恢复外部控制程序；如果 Driver 在 Local 模式下启动，"
                "请保持 Remote 后重启 Driver："
                f"{value}"
            )
        if self._reverse_connected() is False:
            raise RuntimeError(f"{action}前检查失败：UR reverse interface 未连接")
        if value["speed_scaling"] is None or float(value["speed_scaling"]) <= 0.001:
            raise RuntimeError(
                f"{action}前检查失败：UR speed_scaling 为 0 或不可用；"
                "请恢复控制程序并确认示教器速度滑块不为 0："
                f"{value}"
            )
        if not value["limits"]:
            raise RuntimeError(f"{action}前检查失败：UR 关节值异常：{value}")
        if require_steady and not value["steady"]:
            raise RuntimeError(f"{action}前检查失败：UR 未静止：{value}")
        return value

    def _create_stream_publisher(self) -> None:
        from rclpy.duration import Duration
        from rclpy.qos import QoSProfile

        self._trajectory_publisher = self.node.create_publisher(
            self._JointTrajectory, self.trajectory_command_topic,
            QoSProfile(depth=1, lifespan=Duration(seconds=0.25)),
        )

    def prepare_stream_publisher(self) -> None:
        if self.node is None or self._action_client is None:
            raise RuntimeError("UR ROS 2 流式轨迹发布器未连接")
        if self._trajectory_publisher is None:
            self._create_stream_publisher()
        deadline = time.monotonic() + 2.0
        while not self._trajectory_publisher.get_subscription_count():
            if time.monotonic() >= deadline:
                raise RuntimeError("UR 流式轨迹控制器未订阅，未发送目标")
            time.sleep(.01)

    def release_stream_publisher(self) -> None:
        """Release an idle command endpoint without stopping the Driver or feedback."""
        if self.node is not None and self._trajectory_publisher is not None:
            self.node.destroy_publisher(self._trajectory_publisher)
            self._trajectory_publisher = None

    def publish_joint_stream_target(
        self, target: Sequence[float], *, duration: float = 0.2
    ) -> None:
        """Publish one short-horizon joint target for an already checked teleop session.

        ``target`` uses degrees, matching the rest of this project.  This method does
        not run the Dashboard preflight itself because it is intended for a bounded,
        watchdog-protected stream.  Callers must run ``check_motion_ready`` before
        starting and continue monitoring readiness while publishing.
        """
        values = [float(value) for value in target]
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError("UR 流式目标必须包含 6 个有限关节角（deg）")
        limit = float(self.config.joint_limit_deg)
        if any(abs(value) > limit for value in values):
            raise ValueError(f"UR 流式目标关节角超出配置限位 ±{limit} deg")
        horizon = float(duration)
        if not 0.05 <= horizon <= 2.0:
            raise ValueError("UR 流式目标时域必须在 0.05~2.0 s")
        self.prepare_stream_publisher()

        point = self._JointTrajectoryPoint()
        point.positions = [math.radians(value) for value in values]
        point.time_from_start.sec = int(horizon)
        point.time_from_start.nanosec = int(
            (horizon - int(horizon)) * 1_000_000_000
        )
        trajectory = self._JointTrajectory()
        if self.node is not None:
            trajectory.header.stamp = self.node.get_clock().now().to_msg()
        trajectory.joint_names = self.joint_names
        trajectory.points = [point]
        self._trajectory_publisher.publish(trajectory)

    def hold_current_position(self, *, duration: float = 0.15) -> List[float]:
        """Replace the current short trajectory with a hold at measured feedback."""
        current = list(self.stream_state()["joint_positions"])
        self.publish_joint_stream_target(current, duration=duration)
        return current

    def resend_robot_program(self, timeout: float = 10.0,
                             cancel_event: threading.Event | None = None) -> Dict[str, Any]:
        """Resend the headless URScript after the pendant enters Remote mode."""
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("恢复控制程序已取消")
        self.verify_driver_identity()
        try:
            state = self.status("恢复 UR 外部控制程序")
        except TimeoutError:
            # A stopped External Control program does not publish joint state.
            # Dashboard safety/remote checks are still enough to request the
            # Driver's resend service; wait for ROS feedback after it starts.
            mode = self._mode_value(self._dashboard("robotmode"), "robotmode")
            safety = self._mode_value(self._dashboard("safetymode"), "safetymode")
            remote = self._bool_value(
                self._dashboard("is in remote control"), "is in remote control"
            )
            with self._state_lock:
                program_running = self._robot_program_running
                speed_scaling = self._speed_scaling
            state = {
                "mode": mode,
                "safety": safety,
                "remote": remote,
                "program_running": program_running,
                "speed_scaling": speed_scaling,
                "steady": None,
            }
        if state["mode"] != "RUNNING":
            raise RuntimeError(f"UR 模式不是 RUNNING：{state['mode']}")
        if state["safety"] not in SAFE_MODES:
            raise RuntimeError(f"UR 安全模式不允许恢复控制：{state['safety']}")
        if not state["remote"]:
            raise RuntimeError("UR 示教器不是 Remote Control")
        if state.get("steady") is False:
            raise RuntimeError("UR 尚未静止，拒绝恢复控制程序")
        if (state["program_running"] is True and float(state["speed_scaling"] or 0.0) > 0.001
                and self._reverse_connected() is not False):
            return state
        if self._resend_program_client is None or not self._resend_program_client.wait_for_service(
            timeout_sec=2.0
        ):
            raise RuntimeError(
                f"恢复控制程序服务不可用：{self.config.resend_robot_program_service}"
            )
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("恢复控制程序已取消")
        self.cancel_active_motion()
        if state.get("steady") is not None:
            self.hold_current_position(duration=0.1)
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("恢复控制程序已取消")
        response = self._wait_future(
            self._resend_program_client.call_async(self._Trigger.Request()),
            5.0,
            "恢复 UR 外部控制程序服务",
            cancel_event=cancel_event,
        )
        if response is None or not response.success:
            message = "" if response is None else str(response.message)
            raise RuntimeError(f"Driver 拒绝重新发送控制程序：{message}")
        deadline = time.monotonic() + timeout
        last = state
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("恢复控制程序已取消")
            last = self.status("等待 UR 外部控制程序", dashboard_cache_seconds=1.0)
            if (last["program_running"] is True and float(last["speed_scaling"] or 0.0) > 0.001
                    and self._reverse_connected() is not False):
                return last
            time.sleep(0.1)
        raise TimeoutError(
            "Driver 已接受重发请求，但 UR 控制程序仍未运行或 speed_scaling 仍为 0；"
            "如果 Driver 是在 Local 模式下建立连接的，请先停止 Driver，保持 Remote，"
            "再重新启动 Driver；"
            f"当前状态：{last}"
        )

    def _wait_mode(self, accepted: set[str], timeout: float, action: str) -> str:
        deadline = time.monotonic() + timeout
        last = ""
        while time.monotonic() < deadline:
            last = self._mode_value(self._dashboard("robotmode"), "robotmode")
            if last in accepted:
                return last
            time.sleep(0.25)
        raise TimeoutError(f"等待 UR {action}超时，当前 robotmode={last}")

    def power_on(self, timeout: float = 30.0) -> None:
        safety = self._mode_value(self._dashboard("safetymode"), "safetymode")
        if safety not in SAFE_MODES:
            raise RuntimeError(f"UR 安全模式 {safety} 不允许上电")
        mode = self._mode_value(self._dashboard("robotmode"), "robotmode")
        if mode == "RUNNING":
            return
        if mode == "POWER_OFF":
            print(f"[UR Dashboard] {self._dashboard('power on')}", flush=True)
            self._wait_mode({"POWER_ON", "IDLE", "RUNNING"}, timeout, "完成上电")
        mode = self._mode_value(self._dashboard("robotmode"), "robotmode")
        if mode != "RUNNING":
            print(f"[UR Dashboard] {self._dashboard('brake release')}", flush=True)
            self._wait_mode({"RUNNING"}, timeout, "释放抱闸")

    def power_off(self, timeout: float = 30.0) -> None:
        value = self.status("下电")
        if value["mode"] == "POWER_OFF":
            return
        if not value["steady"]:
            raise RuntimeError("UR 仍在运动，拒绝下电")
        print(f"[UR Dashboard] {self._dashboard('power off')}", flush=True)
        self._wait_mode({"POWER_OFF"}, timeout, "完成下电")

    def stop_program(self) -> None:
        value = self.status("停止 PolyScope 程序")
        if not value["steady"]:
            raise RuntimeError("UR 仍在运动，拒绝停止 PolyScope 程序")
        print(f"[UR Dashboard] {self._dashboard('stop')}", flush=True)

    def stop_runtime(self, timeout: float = 10.0) -> None:
        del timeout
        self.stop_program()

    @staticmethod
    def _wait_future(future: Any, timeout: float, action: str,
                     cancel_event: threading.Event | None = None) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError(f"{action}已取消")
            if future.done():
                return future.result()
            time.sleep(0.02)
        raise TimeoutError(f"等待 {action} 超时")

    def _wait_joint_feedback_stable(
        self,
        target: Sequence[float],
        timeout: float,
        settle_time: float,
        stability_delta: float,
        start_delay: float,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if min(timeout, settle_time) <= 0 or min(stability_delta, start_delay) < 0:
            raise ValueError("等待参数不合法")
        time.sleep(start_delay)
        deadline = time.monotonic() + timeout
        stable_since: Optional[float] = None
        previous: Optional[List[float]] = None
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("等待关节稳定已取消")
            snapshot = self._joint_snapshot()
            positions = snapshot["joint_positions"]
            delta = (
                float("inf")
                if previous is None
                else max(abs(a - b) for a, b in zip(positions, previous))
            )
            error = max(abs(a - b) for a, b in zip(positions, target))
            previous = positions
            if (
                delta <= stability_delta
                and snapshot["steady"]
                and error <= float(self.config.goal_tolerance_deg)
            ):
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= settle_time:
                    return
            else:
                stable_since = None
            time.sleep(0.05)
        raise TimeoutError("UR 轨迹 action 已结束，但关节反馈未在目标附近稳定")

    def move_joint(
        self,
        target: Sequence[float],
        acceleration: float = 20.0,
        velocity: float = 10.0,
        wait: bool = True,
        timeout: float = 60.0,
        settle_time: float = 0.5,
        stability_delta: float = 0.1,
        start_delay: float = 0.2,
        cancel_event: threading.Event | None = None,
        smooth: bool = False,
    ) -> None:
        if not math.isfinite(velocity) or velocity <= 0:
            raise ValueError("velocity 必须大于 0 deg/s")
        if smooth and (not math.isfinite(acceleration) or acceleration <= 0):
            raise ValueError("平滑运动 acceleration 必须大于 0 deg/s²")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("关节运动已取消")
        values = [float(value) for value in target]
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError("UR 目标必须包含 6 个有限关节角（deg）")
        limit = float(self.config.joint_limit_deg)
        if any(abs(value) > limit for value in values):
            raise ValueError(f"UR 目标关节角超出配置限位 ±{limit} deg")
        current = self.check_motion_ready("执行 UR 关节运动")["joint_positions"]
        if self._action_client is None or not self._action_client.wait_for_server(timeout_sec=3.0):
            raise RuntimeError(
                f"轨迹 action 不可用：{self.config.trajectory_action}；"
                "请确认 UR 驱动正常；Headless 方式请使用 Remote Control，"
                "非 Headless 方式请运行 External Control 程序"
            )
        max_delta = max(abs(a - b) for a, b in zip(values, current))
        # Quintic interpolation has peak speed 1.875*d/T and acceleration (10/√3)*d/T².
        duration = max(float(self.config.min_trajectory_duration),
                       max_delta * (1.875 if smooth else 1.0) / velocity)
        if smooth:
            duration = max(duration, math.sqrt((10 / math.sqrt(3)) * max_delta / acceleration))
            # Halving the same path's duration doubles peak speed and quadruples acceleration.
            duration *= SMOOTH_TIME_SCALE
        print(
            "[UR 轨迹] "
            f"当前(deg)={[round(value, 2) for value in current]}，"
            f"目标(deg)={[round(value, 2) for value in values]}，"
            f"最大变化={max_delta:.2f} deg，计划时间={duration:.2f} s",
            flush=True,
        )
        point = self._JointTrajectoryPoint()
        point.positions = [math.radians(value) for value in values]
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1_000_000_000)
        goal = self._FollowJointTrajectory.Goal()
        if self.node is not None:
            goal.trajectory.header.stamp = self.node.get_clock().now().to_msg()
        goal.trajectory.joint_names = self.joint_names
        goal.trajectory.points = [point]
        if smooth:
            start = self._JointTrajectoryPoint()
            start.positions = [math.radians(value) for value in current]
            start.velocities = [0.0] * 6
            point.velocities = [0.0] * 6
            start.accelerations = [0.0] * 6
            point.accelerations = [0.0] * 6
            goal.trajectory.points = [start, point]
        goal.goal_time_tolerance.sec = 2
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("关节运动已取消")
        goal_future = self._action_client.send_goal_async(goal)
        goal_handle = self._wait_future(goal_future, 5.0, "轨迹目标受理")
        if goal_handle is None or not goal_handle.accepted:
            raise RuntimeError("UR 轨迹控制器拒绝了目标")
        print("[UR 轨迹] 控制器已受理目标，等待执行完成…", flush=True)
        if not wait:
            return
        with self._active_goal_lock:
            self._active_goal_handle = goal_handle
        try:
            result_wrapper = self._wait_future(
                goal_handle.get_result_async(), timeout + duration + 5.0, "UR 轨迹执行",
                cancel_event=cancel_event,
            )
            if result_wrapper.status != 4 or result_wrapper.result.error_code != 0:
                raise RuntimeError(
                    "UR 轨迹失败："
                    f"status={result_wrapper.status}, code={result_wrapper.result.error_code}, "
                    f"message={result_wrapper.result.error_string}"
                )
            print("[UR 轨迹] action 返回成功，等待关节反馈稳定…", flush=True)
            self._wait_joint_feedback_stable(
                values, timeout, settle_time, stability_delta, start_delay, cancel_event
            )
            print("[UR 轨迹] 关节反馈已在目标附近稳定", flush=True)
        except Exception:
            # A goal waiting at zero speed scaling can otherwise remain active
            # and unexpectedly move after control is restored later.
            try:
                cancel_response = self._wait_future(
                    goal_handle.cancel_goal_async(), 5.0, "超时后取消 UR 轨迹"
                )
                if cancel_response is not None and cancel_response.goals_canceling:
                    print("[UR 轨迹] 异常后已取消滞留目标", flush=True)
            except Exception as cancel_exc:
                print(f"[UR 轨迹] 警告：异常后取消目标失败：{cancel_exc}", flush=True)
            raise
        finally:
            with self._active_goal_lock:
                if self._active_goal_handle is goal_handle:
                    self._active_goal_handle = None

    def cancel_active_motion(self, timeout: float = 5.0) -> bool:
        """Request cancellation of the currently active trajectory action."""
        with self._active_goal_lock:
            goal_handle = self._active_goal_handle
        if goal_handle is None:
            return False
        response = self._wait_future(
            goal_handle.cancel_goal_async(), timeout, "取消 UR 轨迹"
        )
        return bool(response is not None and response.goals_canceling)

    def move_joint_delta(
        self,
        joint: int,
        delta_deg: float,
        acceleration: float = 20.0,
        velocity: float = 5.0,
        timeout: float = 60.0,
        settle_time: float = 0.5,
        stability_delta: float = 0.1,
        start_delay: float = 0.2,
    ) -> List[float]:
        if not 1 <= joint <= 6:
            raise ValueError("joint 必须在 1~6")
        current = self.check_motion_ready("计算 UR 小幅运动目标")["joint_positions"]
        limit = float(self.config.joint_limit_deg)
        target = list(current)
        candidate = current[joint - 1] + delta_deg
        if abs(candidate) > limit:
            candidate = current[joint - 1] - delta_deg
        if abs(candidate) > limit:
            raise ValueError(f"关节 {joint} 附近没有满足配置限位的目标")
        target[joint - 1] = candidate
        self.move_joint(
            target,
            acceleration,
            velocity,
            wait=True,
            timeout=timeout,
            settle_time=settle_time,
            stability_delta=stability_delta,
            start_delay=start_delay,
        )
        return list(current)

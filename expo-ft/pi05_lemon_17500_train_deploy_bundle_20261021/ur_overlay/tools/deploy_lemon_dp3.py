#!/usr/bin/env python3
"""Run the Lemon DP3 policy on the dual UR/O30 workcell."""

from __future__ import annotations

import argparse
from collections import deque
import io
import math
from pathlib import Path
import select
import signal
import socket
import struct
import sys
import threading
import time

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
LEFT_ARM = slice(0, 6)
LEFT_HAND = slice(6, 26)
RIGHT_ARM = slice(26, 32)
RIGHT_HAND = slice(32, 52)


def load_settings(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("部署配置必须是 YAML 映射")
    required = (
        "robot_config", "action_library", "server_host", "server_port",
        "control_hz", "max_run_seconds", "trajectory_duration_s",
        "max_arm_step_deg", "camera_timeout_s", "camera_startup_timeout_s", "depth_scale_m",
        "min_depth_m", "max_depth_m", "pixel_stride", "voxel_size_m",
        "num_points", "crop_min", "crop_max", "left_hand_hold",
        "right_pickup_action", "right_pickup_velocity_deg_s",
    )
    missing = [key for key in required if key not in value]
    if missing:
        raise ValueError("部署配置缺少：" + ", ".join(missing))
    if len(value["left_hand_hold"]) != 20:
        raise ValueError("left_hand_hold 必须包含 20 个关节值")
    if int(value["num_points"]) != 4096:
        raise ValueError("该 checkpoint 契约要求 num_points=4096")
    if value["server_host"] not in {"127.0.0.1", "localhost"}:
        raise ValueError("推理服务只允许使用本机地址")
    if not 1 <= int(value["server_port"]) <= 65535:
        raise ValueError("server_port 必须在 1~65535")
    for key in (
        "control_hz", "max_run_seconds", "trajectory_duration_s",
        "max_arm_step_deg", "camera_timeout_s", "camera_startup_timeout_s", "depth_scale_m",
        "max_depth_m", "pixel_stride", "voxel_size_m",
    ):
        if not math.isfinite(float(value[key])) or float(value[key]) <= 0:
            raise ValueError(f"{key} 必须为正有限数")
    lower = np.asarray(value["crop_min"], dtype=np.float32)
    upper = np.asarray(value["crop_max"], dtype=np.float32)
    if lower.shape != (3,) or upper.shape != (3,) or np.any(lower >= upper):
        raise ValueError("crop_min/crop_max 无效")
    return value


def preprocess_depth(depth: np.ndarray, intrinsics: np.ndarray, settings: dict) -> np.ndarray:
    depth = np.asarray(depth)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if depth.ndim != 2 or intrinsics.shape != (3, 3):
        raise ValueError("深度图或内参形状无效")
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    if not np.isfinite(intrinsics).all() or min(fx, fy) <= 0:
        raise ValueError("深度相机内参无效")
    stride = int(settings["pixel_stride"])
    sampled = depth[::stride, ::stride]
    z = sampled.astype(np.float32)
    if np.issubdtype(depth.dtype, np.integer):
        z *= np.float32(settings["depth_scale_m"])
    valid = np.isfinite(z) & (z >= float(settings["min_depth_m"])) & (
        z <= float(settings["max_depth_m"])
    )
    rows, cols = np.nonzero(valid)
    z = z[valid]
    rows = rows * stride
    cols = cols * stride
    points = np.column_stack(((cols - cx) * z / fx, (rows - cy) * z / fy, z)).astype(
        np.float32, copy=False
    )
    lower = np.asarray(settings["crop_min"], dtype=np.float32)
    upper = np.asarray(settings["crop_max"], dtype=np.float32)
    keep = np.all((points >= lower) & (points <= upper), axis=1)
    for plane in settings.get("clip_planes", []):
        normal = np.asarray(plane["normal"], dtype=np.float64)
        length = np.linalg.norm(normal)
        if normal.shape != (3,) or not np.isfinite(normal).all() or length < 1e-12:
            raise ValueError("点云裁剪平面无效")
        keep &= points @ (normal / length) + float(plane.get("offset", 0)) / length >= float(
            plane.get("margin", 0)
        )
    cropped = points[keep]
    count = int(settings["num_points"])
    if len(cropped) < count:
        raise ValueError(f"裁剪后仅剩 {len(cropped)} 点，少于 {count}")
    voxel = float(settings["voxel_size_m"])
    keys = np.floor(cropped / voxel).astype(np.int64)
    _, indices = np.unique(keys, axis=0, return_index=True)
    candidates = cropped[np.sort(indices)]
    return np.ascontiguousarray(candidates if len(candidates) >= count else cropped)


def pack_state(left_arm, left_hand, right_arm, right_hand) -> np.ndarray:
    values = np.concatenate((left_arm, left_hand, right_arm, right_hand)).astype(np.float32)
    if values.shape != (52,) or not np.isfinite(values).all():
        raise ValueError(f"机器人状态必须是 52 个有限值，实际 {values.shape}")
    return values


def bounded_arm_target(action_rad, current_deg, max_step_deg, joint_limit_deg):
    desired = np.degrees(np.asarray(action_rad, dtype=np.float64))
    current = np.asarray(current_deg, dtype=np.float64)
    if desired.shape != (6,) or current.shape != (6,) or not np.isfinite(desired).all():
        raise ValueError("模型机械臂动作必须包含 6 个有限弧度值")
    if np.any(np.abs(desired) > float(joint_limit_deg)):
        raise ValueError("模型机械臂目标超出配置关节限位")
    delta = desired - current
    bounded = current + np.clip(delta, -float(max_step_deg), float(max_step_deg))
    return bounded.tolist(), bool(np.any(np.abs(delta) > float(max_step_deg)))


def nearest_equivalent_joint_target(target_deg, current_deg, joint_limit_deg):
    """Choose the closest modulo-360 representation allowed by the UR limit."""
    result = []
    limit = float(joint_limit_deg)
    for target, current in zip(target_deg, current_deg, strict=True):
        candidates = [target + 360.0 * turn for turn in range(-2, 3)
                      if abs(target + 360.0 * turn) <= limit]
        if not candidates:
            raise ValueError(f"UR 目标 {target} deg 无有效等价角")
        result.append(min(candidates, key=lambda value: abs(value - current)))
    return result


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = connection.recv(size - len(chunks))
        if not chunk:
            raise ConnectionError("DP3 推理服务提前断开")
        chunks.extend(chunk)
    return bytes(chunks)


def recv_arrays(connection: socket.socket) -> dict[str, np.ndarray]:
    size = struct.unpack("!Q", _recv_exact(connection, 8))[0]
    if not 0 < size <= MAX_MESSAGE_BYTES:
        raise ValueError(f"DP3 响应长度无效：{size}")
    with np.load(io.BytesIO(_recv_exact(connection, size)), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def send_arrays(connection: socket.socket, **arrays: np.ndarray) -> None:
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    payload = stream.getvalue()
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError(f"DP3 请求过大：{len(payload)} bytes")
    connection.sendall(struct.pack("!Q", len(payload)) + payload)


class PolicyClient:
    def __init__(self, host: str, port: int, timeout: float):
        self.host, self.port, self.timeout = host, int(port), float(timeout)
        self.connection: socket.socket | None = None

    def connect(self) -> None:
        self.connection = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.connection.settimeout(self.timeout)

    def infer(self, history) -> tuple[np.ndarray, float]:
        if self.connection is None or len(history) != 2:
            raise RuntimeError("DP3 推理连接或两帧历史尚未准备好")
        send_arrays(
            self.connection,
            points_0=history[0][0], points_1=history[1][0],
            agent_pos=np.stack((history[0][1], history[1][1])),
        )
        response = recv_arrays(self.connection)
        actions = np.asarray(response.get("actions"), dtype=np.float32)
        if actions.shape != (4, 52) or not np.isfinite(actions).all():
            raise ValueError(f"DP3 返回动作无效：{actions.shape}")
        elapsed = float(np.asarray(response.get("inference_seconds", [math.nan]))[0])
        return actions, elapsed

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None


class DepthCamera:
    def __init__(self, settings: dict):
        import rclpy
        from cv_bridge import CvBridge
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image

        self.rclpy = rclpy
        self.context = Context()
        rclpy.init(args=None, context=self.context)
        self.node = rclpy.create_node("lemon_dp3_depth", context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.bridge = CvBridge()
        self.settings = settings
        self.condition = threading.Condition()
        self.info = self.depth = self.received_at = self.error = None
        self.generation = 0
        qos = QoSProfile(depth=10)
        qos.reliability = ReliabilityPolicy.RELIABLE
        qos.durability = DurabilityPolicy.VOLATILE
        self.subscriptions = [
            self.node.create_subscription(
                CameraInfo, settings.get("camera_info_topic", "/cam0/depth/camera_info"),
                self._info_callback, qos,
            ),
            self.node.create_subscription(
                Image, settings.get("depth_topic", "/cam0/depth/image_raw"),
                self._depth_callback, qos,
            ),
        ]
        self.thread = threading.Thread(target=self.executor.spin, name="lemon_depth_spin", daemon=True)
        self.thread.start()

    def _info_callback(self, message) -> None:
        try:
            expected = self.settings.get("depth_frame", "cam0_depth_optical_frame")
            if (message.header.frame_id or "").lstrip("/") != expected:
                raise ValueError(f"深度坐标系错误：{message.header.frame_id!r}，期望 {expected!r}")
            if message.distortion_model not in {"", "plumb_bob"} or any(
                abs(value) > 1e-8 for value in message.d
            ):
                raise ValueError("深度图必须已经去畸变")
            with self.condition:
                self.info = (
                    np.asarray(message.k, dtype=np.float64).reshape(3, 3),
                    int(message.height), int(message.width),
                )
                self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def _depth_callback(self, message) -> None:
        try:
            depth = np.asarray(self.bridge.imgmsg_to_cv2(message, desired_encoding="passthrough"))
            with self.condition:
                if self.info is None:
                    return
                _, height, width = self.info
                if depth.shape != (height, width):
                    raise ValueError(f"深度图尺寸 {depth.shape} 与内参 {(height, width)} 不一致")
                self.depth = np.array(depth, copy=True)
                self.received_at = time.monotonic()
                self.generation += 1
                self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def snapshot(
        self, after_generation: int = -1, timeout_s: float | None = None
    ) -> tuple[np.ndarray, int]:
        deadline = time.monotonic() + float(
            self.settings["camera_timeout_s"] if timeout_s is None else timeout_s
        )
        with self.condition:
            while (
                (self.depth is None or self.info is None or self.generation <= after_generation)
                and self.error is None
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("等待新的 cam0 深度帧超时")
                self.condition.wait(remaining)
            if self.error is not None:
                raise RuntimeError(f"cam0 深度读取失败：{self.error}")
            if self.depth is None or self.info is None or self.received_at is None:
                raise TimeoutError("cam0 深度图或内参尚未就绪")
            if time.monotonic() - self.received_at > float(self.settings["camera_timeout_s"]):
                raise TimeoutError("cam0 深度帧已过期")
            depth = self.depth.copy()
            intrinsics = self.info[0].copy()
            generation = self.generation
        return preprocess_depth(depth, intrinsics, self.settings), generation

    def close(self) -> None:
        if self.node is None:
            return
        self.executor.shutdown()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        for subscription in self.subscriptions:
            self.node.destroy_subscription(subscription)
        self.node.destroy_node()
        if self.rclpy.ok(context=self.context):
            self.rclpy.shutdown(context=self.context)
        self.node = None


class HandConnections:
    def __init__(self, pair_configs):
        from robot_control.hand.driver_process import HandDriverProcess
        from robot_control.hand.ros_hand_client import RosHandClient

        self.clients = {side: RosHandClient(pair_configs[side].hand) for side in ("left", "right")}
        self.drivers = {
            side: HandDriverProcess(
                pair_configs[side].hand, lambda line, s=side: print(f"[{s}] {line}")
            )
            for side in ("left", "right")
        }

    def connect(self, *, read_only: bool = False) -> None:
        for client in self.clients.values():
            client.connect(read_only=read_only)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and any(
            not client.node.count_publishers(client.state_topic)
            for client in self.clients.values()
        ):
            time.sleep(0.1)
        for side, client in self.clients.items():
            if not client.node.count_publishers(client.state_topic):
                print(f"{side}: 未发现 O30 Driver，正在启动…", flush=True)
                self.drivers[side].start()
        for side, client in self.clients.items():
            client.wait_ready(timeout=15.0)
            print(f"{side}: O30 已就绪", flush=True)

    def close(self) -> None:
        for side in ("right", "left"):
            try:
                self.clients[side].disconnect()
            except Exception as exc:
                print(f"{side}: 关闭 O30 客户端失败：{exc}", file=sys.stderr)
        for driver in self.drivers.values():
            try:
                driver.stop()
            except Exception as exc:
                print(f"关闭 O30 Driver 失败：{exc}", file=sys.stderr)


class LemonDeployment:
    def __init__(self, settings: dict, *, run_pickup: bool = False, left_only: bool = False):
        from robot_control.action_library import ActionLibrary
        from robot_control.arm.ur_adapter import UrArmAdapter
        from robot_control.config import load_config

        robot_config = load_config(settings["robot_config"])
        pairs = {pair.hand.side: pair for pair in robot_config.pairs if pair.enabled}
        if set(pairs) != {"left", "right"}:
            raise ValueError("部署需要恰好启用 left/right 两组 UR+O30")
        self.settings = settings
        self.run_pickup = run_pickup
        self.left_only = left_only
        self.controlled_sides = ("left",) if left_only else ("left", "right")
        self.library = ActionLibrary(settings["action_library"])
        self.arms = {side: UrArmAdapter(pairs[side].arm) for side in ("left", "right")}
        self.hands = HandConnections(pairs)
        self.camera: DepthCamera | None = None
        self.policy = PolicyClient(
            settings["server_host"], settings["server_port"],
            settings.get("inference_timeout_s", 30.0),
        )
        self.stop_event = threading.Event()
        self.last_dashboard_check = 0.0

    def connect(self) -> None:
        for side, arm in self.arms.items():
            arm.connect()
            print(f"{side}: UR ROS 客户端已连接", flush=True)
        self.hands.connect()
        self.camera = DepthCamera(self.settings)
        self.policy.connect()
        self.preflight()

    def preflight(self) -> None:
        if self.camera is None:
            raise RuntimeError("深度相机客户端未启动")
        points, _ = self.camera.snapshot(
            timeout_s=float(self.settings["camera_startup_timeout_s"])
        )
        print(f"cam0: 裁剪/体素后 {len(points)} 个候选点", flush=True)
        for side in self.controlled_sides:
            arm = self.arms[side]
            arm.check_motion_ready(f"{side} 部署预检")
            if not arm.trajectory_available(2.0):
                raise RuntimeError(f"{side}: FollowJointTrajectory 不可用")
        self.current_state()
        print("双臂、双手、cam0 和 DP3 推理服务预检通过", flush=True)

    def prepare(self) -> None:
        print("设置左手扶柠檬姿态…", flush=True)
        self.hands.clients["left"].move_position(
            self.settings["left_hand_hold"], wait=True, timeout=12.0
        )
        if self.left_only:
            print("仅左臂模式：右臂保持当前状态，不发送回 Home、抓铲或 DP3 指令。", flush=True)
            return
        if not self.run_pickup:
            print("右手保持当前抓铲姿态，直接进入 DP3 推理。", flush=True)
            return
        home_name = self.settings.get("home_action", "Home_pos")
        home = self.library.dual_points(home_name)[-1]["right"]
        velocity = float(self.settings["right_pickup_velocity_deg_s"])
        print(f"右臂低速返回 {home_name}…", flush=True)
        arm = self.arms["right"]
        current = arm.stream_state(max_age=0.5)["joint_positions"]
        home = nearest_equivalent_joint_target(home, current, arm.config.joint_limit_deg)
        arm.move_joint(home, velocity=velocity, smooth=True)
        points = self.library.combined_points(self.settings["right_pickup_action"])
        print(f"执行右臂/右手抓铲序列，共 {len(points)} 点…", flush=True)
        for index, point in enumerate(points, 1):
            if self.stop_event.is_set():
                raise KeyboardInterrupt
            print(f"抓铲动作 {index}/{len(points)}", flush=True)
            if len(point) == 6:
                current = arm.stream_state(max_age=0.5)["joint_positions"]
                target = nearest_equivalent_joint_target(
                    point, current, arm.config.joint_limit_deg
                )
                arm.move_joint(target, velocity=velocity)
            else:
                self.hands.clients["right"].move_position(point, wait=True, timeout=12.0)
        print("抓铲动作完成，右手保持最后姿态。", flush=True)

    def current_state(self) -> np.ndarray:
        arm_states = {side: arm.stream_state(max_age=0.5) for side, arm in self.arms.items()}
        hand_states = {}
        for side, client in self.hands.clients.items():
            state = client.get_state()
            if state is None or time.monotonic() - state.received_at > float(client.config.state_timeout):
                raise TimeoutError(f"{side}: O30 状态过期")
            hand_states[side] = state.positions
        return pack_state(
            arm_states["left"]["joint_positions_rad"], hand_states["left"],
            arm_states["right"]["joint_positions_rad"], hand_states["right"],
        )

    def runtime_ready(self) -> dict:
        snapshots = {side: arm.stream_state(max_age=0.5) for side, arm in self.arms.items()}
        for side in self.controlled_sides:
            state = snapshots[side]
            if state["program_running"] is not True or float(state["speed_scaling"] or 0) <= 0.001:
                raise RuntimeError(f"{side}: UR 外部控制程序或速度缩放失效")
            if not state["limits"]:
                raise RuntimeError(f"{side}: UR 关节反馈超限")
        now = time.monotonic()
        if now - self.last_dashboard_check >= float(
            self.settings.get("dashboard_check_period_s", 2.0)
        ):
            for side in self.controlled_sides:
                arm = self.arms[side]
                arm.check_motion_ready(
                    f"{side} 部署运行", require_steady=False, verify_identity=False,
                    dashboard_cache_seconds=1.0,
                )
            self.last_dashboard_check = now
        return snapshots

    def operator_stop_requested(self) -> bool:
        if self.stop_event.is_set():
            return True
        if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
            sys.stdin.readline()
            return True
        return False

    def run_policy(self) -> None:
        if self.camera is None:
            raise RuntimeError("相机未连接")
        period = 1.0 / float(self.settings["control_hz"])
        history = deque(maxlen=2)
        generation = -1
        next_tick = time.monotonic()
        while len(history) < 2:
            points, generation = self.camera.snapshot(generation)
            history.append((points, self.current_state()))
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))
        started = time.monotonic()
        command_count = 0
        scope = "左臂" if self.left_only else "双臂"
        print(f"DP3 已接管{scope}；按 Enter 或 Ctrl+C 停止并保持当前位置。", flush=True)
        while not self.operator_stop_requested():
            if time.monotonic() - started >= float(self.settings["max_run_seconds"]):
                print("达到最大运行时间，停止 DP3。", flush=True)
                break
            actions, inference_seconds = self.policy.infer(history)
            for action in actions:
                if self.operator_stop_requested():
                    break
                snapshots = self.runtime_ready()
                clipped = []
                targets = {}
                sections = {"left": LEFT_ARM, "right": RIGHT_ARM}
                for side in self.controlled_sides:
                    section = sections[side]
                    target, was_clipped = bounded_arm_target(
                        action[section], snapshots[side]["joint_positions"],
                        self.settings["max_arm_step_deg"], self.arms[side].config.joint_limit_deg,
                    )
                    targets[side] = target
                    if was_clipped:
                        clipped.append(side)
                for side in self.controlled_sides:
                    self.arms[side].publish_joint_stream_target(
                        targets[side], duration=float(self.settings["trajectory_duration_s"])
                    )
                command_count += 1
                if clipped:
                    print(f"动作 {command_count}: 已限幅 {'/'.join(clipped)}", flush=True)
                next_tick += period
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    print(f"控制周期 overrun {-delay * 1000:.1f} ms", flush=True)
                    next_tick = time.monotonic()
                points, generation = self.camera.snapshot(generation)
                history.append((points, self.current_state()))
            print(
                f"推理 {inference_seconds * 1000:.1f} ms，已发送 {command_count} 个{scope}目标",
                flush=True,
            )

    def hold(self) -> None:
        for side in self.controlled_sides:
            arm = self.arms[side]
            try:
                held = arm.hold_current_position(
                    duration=float(self.settings["trajectory_duration_s"])
                )
                print(f"{side}: 保持当前位置 {[round(value, 2) for value in held]}", flush=True)
            except Exception as exc:
                print(f"{side}: 发送保持目标失败：{exc}", file=sys.stderr)

    def close(self) -> None:
        self.hold()
        self.policy.close()
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        self.hands.close()
        for arm in self.arms.values():
            arm.close()


def self_check() -> None:
    settings = {
        "pixel_stride": 2, "depth_scale_m": 0.001, "min_depth_m": 0.001,
        "max_depth_m": 10.0, "crop_min": [-2, -2, 0.5], "crop_max": [2, 2, 2],
        "clip_planes": [], "voxel_size_m": 0.005, "num_points": 4096,
    }
    depth = np.full((200, 200), 1000, dtype=np.uint16)
    cloud = preprocess_depth(
        depth, np.array([[100, 0, 100], [0, 100, 100], [0, 0, 1]]), settings
    )
    assert cloud.shape[1:] == (3,) and len(cloud) >= 4096
    state = pack_state(np.zeros(6), np.zeros(20), np.ones(6), np.ones(20))
    assert state.shape == (52,) and np.all(state[RIGHT_ARM] == 1)
    target, clipped = bounded_arm_target(
        np.radians([3, -3, 0, 0, 0, 0]), [0] * 6, 2, 360
    )
    assert clipped and target[:2] == [2.0, -2.0]
    equivalent = nearest_equivalent_joint_target(
        [181.5, -181.5, 0, 0, 0, 0], [-148, 148, 0, 0, 0, 0], 360
    )
    assert equivalent[:2] == [-178.5, 178.5]
    left, right = socket.socketpair()
    try:
        send_arrays(left, values=np.arange(12, dtype=np.float32).reshape(4, 3))
        assert np.array_equal(recv_arrays(right)["values"], np.arange(12).reshape(4, 3))
    finally:
        left.close()
        right.close()
    print("Lemon deployment self-check passed")


def rpc_self_check(settings: dict) -> None:
    """Run one checkpoint inference without connecting to robot hardware."""
    lower = np.asarray(settings["crop_min"], dtype=np.float32)
    upper = np.asarray(settings["crop_max"], dtype=np.float32)
    rng = np.random.default_rng(7)
    points = rng.uniform(lower, upper, size=(max(int(settings["num_points"]), 30_000), 3)).astype(
        np.float32
    )
    state = np.zeros(52, dtype=np.float32)
    client = PolicyClient(
        settings["server_host"], settings["server_port"],
        settings.get("inference_timeout_s", 30.0),
    )
    try:
        client.connect()
        elapsed_ms = []
        for _ in range(3):
            actions, elapsed = client.infer([(points, state), (points, state)])
            elapsed_ms.append(elapsed * 1000)
    finally:
        client.close()
    print(
        f"Checkpoint RPC self-check passed: actions={actions.shape}, "
        f"inference_ms={[round(value, 1) for value in elapsed_ms]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "robot_control/config/lemon_dp3_deploy.yaml",
    )
    parser.add_argument("--execute", action="store_true", help="允许向真机发送动作")
    pickup = parser.add_mutually_exclusive_group()
    pickup.add_argument(
        "--run-pickup", action="store_true",
        help="显式执行旧版右臂回 Home 和 hand1 抓铲流程（默认不执行）",
    )
    pickup.add_argument(
        "--skip-pickup", action="store_true",
        help="兼容旧命令；现默认已从当前位置直接推理，可省略",
    )
    parser.add_argument(
        "--left-only", action="store_true",
        help="仅运行左臂 DP3；右臂不回 Home、不抓铲、不接收动作或保持指令",
    )
    parser.add_argument("--yes", action="store_true", help="跳过终端 RUN 确认")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--rpc-self-check", action="store_true")
    args = parser.parse_args()
    if args.left_only and args.run_pickup:
        parser.error("--left-only 禁用右臂控制，不能与 --run-pickup 同时使用")
    if args.self_check:
        self_check()
        return
    settings = load_settings(args.config.expanduser().resolve())
    if args.rpc_self_check:
        rpc_self_check(settings)
        return
    if not args.execute:
        from robot_control.action_library import ActionLibrary
        from robot_control.config import load_config

        load_config(settings["robot_config"])
        library = ActionLibrary(settings["action_library"])
        library.dual_points(settings.get("home_action", "Home_pos"))
        library.combined_points(settings["right_pickup_action"])
        print("静态部署检查通过；加入 --execute 才会连接并运动真机。")
        return
    if not args.yes:
        description = (
            "即将只控制左臂真机：设置左手姿态后由 DP3 控制左臂；右臂不接收任何指令。"
            if args.left_only else
            "即将从当前姿态直接控制双臂：右手应已可靠握住铲子，"
            "不执行回 Home/hand1。"
        )
        answer = input(
            description +
            "确认工作区无人且急停可用，输入 RUN："
        )
        if answer.strip() != "RUN":
            raise SystemExit("未确认，部署取消")
    deployment = LemonDeployment(
        settings, run_pickup=args.run_pickup, left_only=args.left_only
    )
    signal.signal(signal.SIGINT, lambda *_: deployment.stop_event.set())
    signal.signal(signal.SIGTERM, lambda *_: deployment.stop_event.set())
    try:
        deployment.connect()
        deployment.prepare()
        deployment.run_policy()
    finally:
        deployment.close()


if __name__ == "__main__":
    main()

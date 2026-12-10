#!/usr/bin/env python3
"""Run a Lemon Pi0.5 policy on the dual UR/O30 workcell."""

from __future__ import annotations

import argparse
from collections import deque
import itertools
import json
import math
from pathlib import Path
import select
import signal
import sys
import threading
import time

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, "/home/descfly/hmj/pi05/packages/openpi-client/src")
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from deploy_lemon_dp3 import (  # noqa: E402
    HandConnections,
    LemonDeployment,
    bounded_arm_target,
    pack_state,
)


CAMERAS = ("cam0", "cam1", "cam2")
DEPTH_CONTRACT = {
    "depth_range_m": [0.1, 1.0],
    "depth_encoding": "invalid=0; valid=1+round(254*(metres-0.1)/0.9); repeated RGB",
    "depth_resize": "nearest_with_pad",
    "depth_uint16_scale_m": 0.001,
}
LEFT_ARM = slice(0, 6)
RIGHT_ARM = slice(6, 12)


def load_settings(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = (
        "robot_config", "action_library", "server_host", "server_port", "prompt",
        "control_hz", "action_chunk_size", "max_run_seconds", "trajectory_duration_s",
        "max_arm_step_deg", "camera_timeout_s", "camera_startup_timeout_s",
        "max_camera_skew_ms", "camera_sync_buffer_size", "camera_topics", "left_hand_hold", "right_pickup_action",
        "right_pickup_velocity_deg_s",
    )
    if not isinstance(value, dict) or any(key not in value for key in required):
        raise ValueError("Pi0.5 部署配置缺少必需字段")
    if value["server_host"] not in {"127.0.0.1", "localhost"}:
        raise ValueError("推理服务只允许使用本机地址")
    if type(value.get("with_depth", False)) is not bool:
        raise ValueError("with_depth 必须为布尔值")
    for key in ("latency_compensation", "keep_hands_current", "mask_right_wrist"):
        if type(value.get(key, False)) is not bool:
            raise ValueError(f"{key} 必须为布尔值")
    cameras = (*CAMERAS, "cam0_depth") if value.get("with_depth") else CAMERAS
    if set(value["camera_topics"]) != set(cameras):
        raise ValueError(f"camera_topics 必须恰好包含 {cameras}")
    if value.get("with_depth"):
        if type(value.get("left_wrist_valid", True)) is not bool:
            raise ValueError("left_wrist_valid 必须为布尔值")
        for key, maximum in (("max_frame_age_s", 0.15), ("max_rgb_depth_skew_ms", 100)):
            number = float(value[key])
            if not math.isfinite(number) or not 0 < number <= maximum:
                raise ValueError(f"{key} 必须为正数且不能超过训练阈值 {maximum}")
        latency = float(value["max_observation_latency_s"])
        if not math.isfinite(latency) or not value["max_frame_age_s"] <= latency <= 1.0:
            raise ValueError("max_observation_latency_s 必须在帧间阈值与 1 秒之间")
    if len(value["left_hand_hold"]) != 20:
        raise ValueError("left_hand_hold 必须包含 20 个关节值")
    if not 1 <= int(value["server_port"]) <= 65535:
        raise ValueError("server_port 必须在 1~65535")
    for key in (
        "control_hz", "action_chunk_size", "trajectory_duration_s",
        "max_arm_step_deg", "camera_timeout_s", "camera_startup_timeout_s",
        "max_camera_skew_ms", "inference_timeout_s", "right_pickup_velocity_deg_s",
    ):
        if not math.isfinite(float(value[key])) or float(value[key]) <= 0:
            raise ValueError(f"{key} 必须为正有限数")
    max_run_seconds = value["max_run_seconds"]
    if max_run_seconds is not None and (
        isinstance(max_run_seconds, bool)
        or not math.isfinite(float(max_run_seconds))
        or float(max_run_seconds) <= 0
    ):
        raise ValueError("max_run_seconds 必须为正数，或设置为 null 表示不限制运行时长")
    if int(value["action_chunk_size"]) > 50:
        raise ValueError("action_chunk_size 不能超过模型的 50 步 horizon")
    if int(value["camera_sync_buffer_size"]) < 2:
        raise ValueError("camera_sync_buffer_size 必须至少为 2")
    if "phase_agent" in value:
        from robot_control.phase_transition import PhaseTransitionSettings
        agent = value["phase_agent"]
        if not isinstance(agent, dict) or not {"model_path", "python_path", "temporal"} <= agent.keys():
            raise ValueError("phase_agent 必须包含 model_path、python_path、temporal")
        for key in ("model_path", "python_path"):
            if not Path(agent[key]).is_file():
                raise ValueError(f"phase_agent {key} 不存在：{agent[key]}")
        PhaseTransitionSettings(**agent["temporal"])
        for key in ("timeout_s", "max_observation_age_s", "poll_interval_s"):
            number = agent[key]
            if isinstance(number, bool) or not math.isfinite(float(number)) or not 0 < float(number) <= 2:
                raise ValueError(f"phase_agent {key} 必须在 (0, 2] 秒内")
        if agent.get("device") != "cpu":
            raise ValueError("自动阶段识别使用 CPU，避免占用动作模型显存")
        if not 0 < float(value.get("max_frame_age_s", 0)) <= .15:
            raise ValueError("自动阶段模式 max_frame_age_s 必须在 (0, 0.15] 秒内")
    return value


def phase_prompt(path: Path, phase: int) -> str:
    tasks = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        index, prompt = item["task_index"], item["task"]
        if type(index) is not int or index in tasks or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"阶段提示无效：{path}")
        tasks[index] = prompt
    if set(tasks) != set(range(5)):
        raise ValueError(f"阶段提示必须包含 0–4：{path}")
    return tasks[phase]


def closest_frame_set(buffers, after: dict[str, int], now: float, max_age: float,
                      max_skew_ms: float | None = None):
    pools = [
        [frame for frame in buffers[name]
         if frame[3] > after[name] and now - frame[2] <= max_age]
        for name in buffers
    ]
    if any(not pool for pool in pools):
        return None
    def rank(frames):
        stamps = [frame[1] for frame in frames]
        oldest = min(stamps)
        skew = max(stamps) - oldest
        if max_skew_ms is None:
            return (0, skew, 0)
        if skew <= max_skew_ms * 1e6:
            return (0, -oldest, skew)
        return (1, skew, 0)

    return min(itertools.product(*pools), key=rank)


def encode_depth(raw, encoding):
    """Exactly the converter's 10–100 cm, native-grid depth representation."""
    raw = np.asarray(raw)
    expected = {"16UC1": np.dtype('uint16'), "32FC1": np.dtype('float32')}
    if encoding not in expected or raw.ndim != 2 or raw.dtype != expected[encoding]:
        raise ValueError(f"深度格式无效：{encoding}/{raw.shape}/{raw.dtype}")
    metres = raw.astype(np.float32)
    if encoding == "16UC1":
        metres *= DEPTH_CONTRACT["depth_uint16_scale_m"]
    valid = np.isfinite(metres) & (metres >= np.float32(0.1)) & (metres <= np.float32(1.0))
    gray = np.zeros(raw.shape, dtype=np.uint8)
    gray[valid] = (1 + np.rint(254 * (metres[valid] - 0.1) / 0.9)).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=-1)


def rgbd_frame_set(buffers, after, now, wall_ns, settings):
    # Conversion aligns to a common timeline, not to the time packets reach the host.
    age = float(settings["max_frame_age_s"])
    latency = float(settings.get("max_observation_latency_s", age))
    pools = {}
    for name, frames in buffers.items():
        candidates = [f for f in frames if f[3] > after[name]
                      and 0 <= now - f[2] <= latency and 0 <= wall_ns - f[1] <= latency * 1e9]
        if not candidates:
            return None
        pools[name] = candidates
    # A valid RGB frame may be just after the latest depth frame. Try common reference
    # instants newest-first, instead of forcing the reference to the slowest camera.
    for reference in sorted({f[1] for pool in pools.values() for f in pool}, reverse=True):
        selected = []
        for pool in pools.values():
            causal = [f for f in pool if 0 <= reference - f[1] <= age * 1e9]
            if not causal:
                break
            selected.append(max(causal, key=lambda f: f[1]))
        if len(selected) != len(pools):
            continue
        stamps = dict(zip(buffers, (f[1] for f in selected)))
        if max(stamps.values()) - min(stamps.values()) > settings["max_camera_skew_ms"] * 1e6:
            continue
        if abs(stamps['cam0'] - stamps['cam0_depth']) <= settings['max_rgb_depth_skew_ms'] * 1e6:
            return selected
    return None


def aligned_robot_state(buffers, reference, max_age):
    values = []
    for name in ('left_arm', 'left_hand', 'right_arm', 'right_hand'):
        candidates = [(stamp, value) for stamp, value in buffers[name]
                      if 0 <= reference - stamp <= max_age]
        if not candidates:
            history = buffers[name]
            detail = f"缓存 {len(history)} 条"
            if history:
                detail += (f"，状态相对图像时刻覆盖 {(history[0][0] - reference) * 1000:+.0f}"
                           f" 至 {(history[-1][0] - reference) * 1000:+.0f} ms")
            raise TimeoutError(f"{name}: 缺少与图像时刻对齐的机器人状态（{detail}）")
        values.append(max(candidates, key=lambda item: item[0])[1])
    return pack_state(*values)


def current_action_index(reference, now, hz, previous, horizon):
    index = max(previous + 1, math.ceil(max(0, now - reference) * hz))
    if index >= horizon:
        raise TimeoutError("图像与推理延迟已超过动作预测范围，停止发送动作")
    return index


class RgbCameras:
    def __init__(self, settings: dict):
        import rclpy
        from cv_bridge import CvBridge
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image

        self.rclpy = rclpy
        self.context = Context()
        rclpy.init(args=None, context=self.context)
        self.node = rclpy.create_node("lemon_pi05_rgb", context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.bridge = CvBridge()
        self.settings = settings
        cameras = (*CAMERAS, "cam0_depth") if settings.get("with_depth") else CAMERAS
        if settings.get("mask_right_wrist"):
            cameras = tuple(name for name in cameras if name != "cam2")
        self.condition = threading.Condition()
        self.frames = {
            name: deque(maxlen=int(settings["camera_sync_buffer_size"])) for name in cameras
        }
        self.generations = {name: 0 for name in cameras}
        self.error = None
        self.subscriptions = [
            self.node.create_subscription(
                Image, settings["camera_topics"][name],
                lambda message, camera=name: self._callback(camera, message),
                qos_profile_sensor_data,
            )
            for name in cameras
        ]
        self.thread = threading.Thread(target=self.executor.spin, name="lemon_pi05_rgb_spin", daemon=True)
        self.thread.start()

    def _callback(self, camera: str, message) -> None:
        try:
            if camera == "cam0_depth":
                raw = self.bridge.imgmsg_to_cv2(message, desired_encoding="passthrough")
                image = encode_depth(raw, message.encoding)
                if not np.any(image):
                    raise ValueError("头部深度图在 10–100 cm 内没有有效像素")
            else:
                image = np.asarray(self.bridge.imgmsg_to_cv2(message, desired_encoding="rgb8"))
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError(f"{camera} RGB 格式无效：{image.shape}/{image.dtype}")
            stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)
            if stamp_ns <= 0:
                raise ValueError(f"{camera} header.stamp 无效")
            with self.condition:
                if (self.settings.get("auto_phases") and self.frames[camera]
                        and stamp_ns <= self.frames[camera][-1][1]):
                    # Replayed frames must not vote again or extend stream freshness.
                    return
                self.generations[camera] += 1
                self.frames[camera].append(
                    (np.array(image, copy=True), stamp_ns, time.monotonic(), self.generations[camera])
                )
                self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def snapshot(self, after: dict[str, int] | None = None, timeout_s: float | None = None):
        deadline = time.monotonic() + float(timeout_s or self.settings["camera_timeout_s"])
        cameras = tuple(self.frames)
        after = after or {name: -1 for name in cameras}
        with self.condition:
            while self.error is None:
                now = time.monotonic()
                if self.settings.get("with_depth"):
                    selected = rgbd_frame_set(self.frames, after, now, time.time_ns(), self.settings)
                else:
                    selected = closest_frame_set(
                        self.frames, after, now, float(self.settings["camera_timeout_s"]),
                        float(self.settings["max_camera_skew_ms"]),
                    )
                if selected is not None:
                    stamps = [frame[1] for frame in selected]
                    skew_ms = (max(stamps) - min(stamps)) / 1e6
                    if skew_ms <= float(self.settings["max_camera_skew_ms"]):
                        reference_ns = max(stamps)
                        self.last_snapshot_monotonic = now - (time.time_ns() - reference_ns) / 1e9
                        self.last_snapshot_age_ms = (time.time_ns() - reference_ns) / 1e6
                        self.last_snapshot_skew_ms = skew_ms
                        images = {name: selected[index][0].copy() for index, name in enumerate(cameras)}
                        if self.settings.get("mask_right_wrist"):
                            # Placeholder only: excluded from subscriptions, synchronization and freshness.
                            images["cam2"] = np.zeros((480, 640, 3), dtype=np.uint8)
                        return images, {name: selected[index][3] for index, name in enumerate(cameras)}
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    details = []
                    for name in cameras:
                        if not self.frames[name]:
                            details.append(f"{name}: 未收到图像")
                            continue
                        frame = self.frames[name][-1]
                        details.append(
                            f"{name}: 接收距今 {(now - frame[2]) * 1000:.0f} ms，"
                            f"时间戳距今 {(time.time() - frame[1] / 1e9) * 1000:.0f} ms，"
                            f"新帧={frame[3] > after[name]}"
                        )
                    diagnostics = "; ".join(details)
                    if selected is None:
                        raise TimeoutError(f"等待相机新鲜同步帧超时：{diagnostics}")
                    raise TimeoutError(
                        f"相机无法在阈值内同步：当前缓存最小偏差 {skew_ms:.1f} ms；{diagnostics}"
                    )
                self.condition.wait(remaining)
            if self.error is not None:
                raise RuntimeError(f"相机读取失败：{self.error}")

    def assert_fresh(self):
        """Check current streams, including after inference and throughout an action chunk."""
        with_depth = self.settings.get("with_depth", False)
        if not with_depth and not self.settings.get("latency_compensation", False):
            return
        with self.condition:
            if self.error is not None:
                raise RuntimeError(f"相机读取失败：{self.error}")
            after = dict.fromkeys(self.frames, -1)
            if with_depth:
                fresh = rgbd_frame_set(self.frames, after, time.monotonic(), time.time_ns(), self.settings)
            else:
                max_age = float(self.settings["camera_timeout_s"])
                fresh = closest_frame_set(self.frames, after, time.monotonic(), max_age,
                                          float(self.settings["max_camera_skew_ms"]))
                if fresh is not None and time.time_ns() - max(frame[1] for frame in fresh) > max_age * 1e9:
                    fresh = None
            if fresh is None:
                details = []
                for name, frames in self.frames.items():
                    if not frames:
                        details.append(f'{name}: 无图像')
                    else:
                        details.append(f'{name}: 接收距今 {(time.monotonic()-frames[-1][2])*1000:.0f} ms，'
                                       f'时间戳距今 {(time.time()-frames[-1][1]/1e9)*1000:.0f} ms')
                mode = "RGB-D" if with_depth else "RGB"
                raise TimeoutError(f"{mode} 图像过期或不同步，停止发送动作；" + "; ".join(details))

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


class Pi05Client:
    def __init__(self, host: str, port: int, timeout: float, *, with_depth=False, mask_right_wrist=False):
        self.uri = f"ws://{host}:{int(port)}"
        self.timeout = float(timeout)
        self.connection = None
        self.metadata = {}
        self.with_depth = with_depth
        self.mask_right_wrist = mask_right_wrist

    def connect(self) -> None:
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        self.msgpack_numpy = msgpack_numpy
        self.connection = connect(
            self.uri, compression=None, max_size=None, open_timeout=self.timeout, legacy=True
        )
        self.metadata = msgpack_numpy.unpackb(self.connection.recv(timeout=self.timeout))
        self.validate_metadata()

    def validate_metadata(self):
        expected = {"model_family": "pi05", "state_dim": 52, "action_dim": 12,
                    "action_horizon": 50, "action_hz": 10,
                    "action_semantics": "absolute_joint_target_rad",
                    "image_keys": ["cam0", "cam1", "cam2"],
                    "image_color_order": "RGB"}
        if self.with_depth:
            expected.update(DEPTH_CONTRACT)
            expected["image_keys"] = [*CAMERAS, "cam0_depth"]
        if self.mask_right_wrist:
            expected["mask_right_wrist"] = True
        if any(self.metadata.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Pi0.5 服务合同不匹配：{self.metadata}")
        for key in ("checkpoint_sha256", "norm_stats_sha256", "openpi_git_revision"):
            if not isinstance(self.metadata.get(key), str) or not self.metadata[key]:
                raise ValueError(f"Pi0.5 服务缺少 {key}：{self.metadata}")

    def infer(self, observation: dict) -> tuple[np.ndarray, float]:
        if self.connection is None:
            raise RuntimeError("Pi0.5 推理服务尚未连接")
        started = time.monotonic()
        self.connection.send(self.msgpack_numpy.packb(observation))
        response = self.connection.recv(timeout=self.timeout)
        if isinstance(response, str):
            raise RuntimeError(f"Pi0.5 推理服务错误：\n{response}")
        result = self.msgpack_numpy.unpackb(response)
        actions = np.asarray(result.get("actions"), dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 12 or not np.isfinite(actions).all():
            raise ValueError(f"Pi0.5 返回动作无效：{actions.shape}")
        return actions, time.monotonic() - started

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None


class Pi05Deployment(LemonDeployment):
    def __init__(self, settings: dict, *, run_pickup: bool = False, left_only: bool = False,
                 right_only: bool = False, shadow: bool = False):
        super().__init__(settings, run_pickup=run_pickup, left_only=left_only)
        if right_only:
            self.controlled_sides = ("right",)
        self.shadow = shadow
        self._advance_on_enter = False
        if shadow:
            self.controlled_sides = ()
        self.camera = None
        self.policy = Pi05Client(
            settings["server_host"], settings["server_port"], settings["inference_timeout_s"],
            with_depth=settings.get("with_depth", False),
            mask_right_wrist=settings.get("mask_right_wrist", False),
        )
        self.state_thread = None
        self.state_lock = threading.Lock()
        self.state_history = {name: deque(maxlen=128) for name in
                              ('left_arm', 'left_hand', 'right_arm', 'right_hand')}
        self.state_errors = {}
        self.phase_recording = None
        self.recording_failure = None
        self.phase_agent = None
        self.phase_gate = None
        if settings.get("auto_phases"):
            from robot_control.phase_agent_client import PhaseAgentClient
            from robot_control.phase_transition import PhaseTransitionGate, PhaseTransitionSettings
            agent = settings["phase_agent"]
            self.phase_agent = PhaseAgentClient(
                agent["model_path"], python_path=agent["python_path"],
                device=agent["device"], timeout_s=agent["timeout_s"])
            self.phase_gate = PhaseTransitionGate(PhaseTransitionSettings(**agent["temporal"]))

    def record_states(self):
        while not self.stop_event.is_set():
            samples = {}
            errors = {}
            for side, arm in self.arms.items():
                try:
                    value = arm.stream_state(max_age=self.settings['max_frame_age_s'])
                    samples[f'{side}_arm'] = (time.monotonic() - value['feedback_age_s'],
                                              value['joint_positions_rad'])
                except (TimeoutError, RuntimeError) as exc:
                    errors[f'{side}_arm'] = str(exc)
            for side, client in self.hands.clients.items():
                value = client.get_state()
                if value is not None:
                    samples[f'{side}_hand'] = (value.received_at, list(value.positions))
                else:
                    errors[f'{side}_hand'] = '尚未收到 O30 状态'
            with self.state_lock:
                self.state_errors = errors
                for name, sample in samples.items():
                    history = self.state_history[name]
                    if not history or sample[0] > history[-1][0]:
                        history.append(sample)
            self.stop_event.wait(0.02)

    def aligned_state(self, reference):
        with self.state_lock:
            try:
                return aligned_robot_state(self.state_history, reference, self.settings['max_frame_age_s'])
            except TimeoutError as exc:
                details = '; '.join(f'{name}: {error}' for name, error in self.state_errors.items())
                raise TimeoutError(f'{exc}' + (f'；当前反馈异常：{details}' if details else '')) from exc

    def synchronized_observation(self, after=None, timeout_s=None):
        """Wait for camera and feedback histories to cover the same instant, within one deadline."""
        deadline = time.monotonic() + float(timeout_s or self.settings['camera_timeout_s'])
        last_error = '尚未收到完整观测'
        while not self.stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'等待图像与机器人状态同步超时：{last_error}')
            try:
                images, generations = self.camera.snapshot(
                    after, timeout_s=min(remaining, self.settings['camera_timeout_s']))
            except TimeoutError as exc:
                last_error = str(exc)
                continue
            reference = (self.camera.last_snapshot_monotonic
                         if self.settings.get('with_depth') or self.settings.get('latency_compensation') else None)
            try:
                state = (self.aligned_state(reference)
                         if self.settings.get('with_depth') or self.settings.get('auto_phases')
                         else self.current_state())
            except TimeoutError as exc:
                last_error = str(exc)
                # A missing past state cannot be backfilled. Wait for a newer camera instant.
                after = generations
                continue
            return images, generations, state, reference
        raise InterruptedError('已停止等待同步观测')

    def close(self):
        self.stop_event.set()
        if self.state_thread is not None:
            self.state_thread.join(timeout=1)
        try:
            super().close()
        finally:
            try:
                if self.phase_recording is not None:
                    self.phase_recording.close(failure=self.recording_failure)
            finally:
                if getattr(self, "phase_agent", None) is not None:
                    self.phase_agent.close()

    def start_phase_recording(self, root: Path):
        from robot_control.phase_recording import PhaseRecording
        self.phase_recording = PhaseRecording(self.settings, self.policy.metadata)
        self.phase_recording.manifest["execution_mode"] = "shadow" if self.shadow else "execute"
        if getattr(self, "phase_agent", None) is not None:
            self.phase_recording.manifest["phase_agent_model"] = self.phase_agent.metadata
        path = self.phase_recording.start(root, stop_event=self.stop_event)
        events = "agent概率及自动切换" if self.settings.get("auto_phases") else "回车确认"
        print(f"监督录制已开始：{path}；{events}会与相机和机器人状态一起保存。", flush=True)

    def phase_event(self, kind: str, **values):
        recorder = getattr(self, "phase_recording", None)
        if recorder is not None:
            recorder.event(kind, ros_time_ns=self.camera.node.get_clock().now().nanoseconds,
                           **values)

    def runtime_ready(self):
        recorder = getattr(self, "phase_recording", None)
        if recorder is not None:
            recorder.check_running()
        return super().runtime_ready()

    def prepare(self) -> None:
        if self.shadow:
            print("影子模式：不发送任何 UR/O30 指令。", flush=True)
            return
        if self.settings.get("keep_hands_current"):
            print("保持双手当前姿态，不发送准备动作。", flush=True)
            return
        super().prepare()

    def connect(self) -> None:
        if getattr(self, "phase_agent", None) is not None:
            self.phase_agent.start()
            print("六状态 agent 已加载并完成 CPU 预热。", flush=True)
        for side, arm in self.arms.items():
            arm.connect(read_only=self.shadow)
            print(f"{side}: UR ROS 客户端已连接", flush=True)
        self.hands.connect(read_only=self.shadow)
        if self.settings.get('with_depth') or self.settings.get('auto_phases'):
            self.state_thread = threading.Thread(target=self.record_states, daemon=True, name='lemon_state_history')
            self.state_thread.start()
        if self.camera is None:
            self.camera = RgbCameras(self.settings)
        self.policy.connect()
        expected = self.settings.get("expected_policy_checkpoint_sha256")
        if expected or self.settings.get("auto_phases"):
            if not expected or self.policy.metadata.get("checkpoint_sha256") != expected:
                raise ValueError("部署配置与实际动作 checkpoint 不匹配；请启动该配置指定的模型服务")
        self.preflight()

    def preflight(self) -> None:
        images, _, _, _ = self.synchronized_observation(timeout_s=self.settings['camera_startup_timeout_s'])
        print("相机输入已同步：" + ", ".join(f"{name}={image.shape}" for name, image in images.items()))
        if self.settings.get("mask_right_wrist"):
            print("右手相机已屏蔽：未订阅 cam2，模型服务已确认 attention mask=False。", flush=True)
        for side in self.controlled_sides:
            arm = self.arms[side]
            arm.check_motion_ready(f"{side} Pi0.5 部署预检")
            if not arm.trajectory_available(2.0):
                raise RuntimeError(f"{side}: FollowJointTrajectory 不可用")
        self.current_state()
        print("UR、O30、启用的相机和 Pi0.5 推理服务预检通过", flush=True)

    def operator_stop_requested(self) -> bool:
        if self.settings.get("auto_phases"):
            if getattr(self, "_phase_advance_requested", False):
                return True
            if super().operator_stop_requested():
                self.stop_event.set()
                return True
            return False
        if not getattr(self, "_advance_on_enter", False):
            return super().operator_stop_requested()
        if self.stop_event.is_set() or self._phase_advance_requested:
            return True
        if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
            sys.stdin.readline()
            from robot_control.phase_recording import PHASE_BOUNDARIES
            self.phase_event("human_confirmation", from_phase=self.phase,
                             to_phase=self.phase + 1 if self.phase < 4 else None,
                             boundary=PHASE_BOUNDARIES[self.phase] if self.phase < 4 else None,
                             command="advance" if self.phase < 4 else "finish",
                             after_motion_timeout=getattr(self, "_waiting_after_timeout", False))
            self._phase_advance_requested = True
            return True
        return False

    def run_phases(self, tasks_path: Path) -> None:
        automatic = self.settings.get("auto_phases", False)
        self._advance_on_enter = not automatic
        try:
            for phase in range(5):
                if self.stop_event.is_set():
                    break
                self._phase_advance_requested = False
                self._agent_confirming = False
                self._waiting_after_timeout = False
                self.phase = phase
                self.settings["prompt"] = phase_prompt(tasks_path, phase)
                # Match the training labels: state0 moves only the left arm;
                # state1-4 move only the right arm. Hold the other arm before
                # each phase so stale targets cannot move it.
                self.controlled_sides = () if self.shadow else (("left",) if phase == 0 else ("right",))
                if not self.shadow:
                    held_side = "right" if phase == 0 else "left"
                    self.arms[held_side].hold_current_position(
                        duration=float(self.settings["trajectory_duration_s"])
                    )
                print(f"阶段 {phase}/4：{self.settings['prompt']}", flush=True)
                self.phase_event("phase_start", phase=phase, prompt=self.settings["prompt"],
                                 controlled_sides=list(self.controlled_sides))
                self.run_policy()
                if self.stop_event.is_set():
                    break
                reason = ("agent_transition" if automatic else "human_confirmation") if self._phase_advance_requested else "timeout"
                self.phase_event("phase_motion_end", phase=phase, reason=reason)
                if not self.shadow:
                    for side in self.controlled_sides:
                        self.arms[side].hold_current_position(
                            duration=float(self.settings["trajectory_duration_s"])
                        )
                if automatic and not self._phase_advance_requested:
                    raise TimeoutError(f"阶段{phase}达到运动时限但agent未确认完成；停止自动部署并保持，禁止超时跳阶段")
                if getattr(self, "phase_recording", None) is not None and not self._phase_advance_requested:
                    self._waiting_after_timeout = True
                    next_action = "进入下一阶段" if phase < 4 else "结束本次运行"
                    print(f"已到 {self.settings['max_run_seconds']} 秒运动上限，保持当前位置。"
                          f"回车确认{next_action}，Ctrl+C 中止；超时不产生成功标签。", flush=True)
                    while not self.operator_stop_requested():
                        self.phase_recording.check_running()
                        self.stop_event.wait(.05)
                if self.stop_event.is_set():
                    break
                self.phase_event("phase_end", phase=phase,
                                 reason=("agent_transition" if automatic else "human_confirmation")
                                 if self._phase_advance_requested else "automatic_timeout")
            if automatic and not self.stop_event.is_set():
                print("agent已连续确认任务完成，停止动作并保持当前位置。", flush=True)
            self.phase_event("sequence_end", reason="interrupted" if self.stop_event.is_set() else "finished")
        except BaseException as exc:
            self.recording_failure = f"{type(exc).__name__}: {exc}"
            self.phase_event("sequence_end", reason="error", detail=self.recording_failure)
            raise
        finally:
            self._advance_on_enter = False
            if not self.shadow:
                self.controlled_sides = ("left", "right")

    def update_phase_agent(self, images, state, reference):
        limit = self.settings["phase_agent"]["max_observation_age_s"]
        if reference is None or not 0 <= time.monotonic() - reference <= limit:
            raise TimeoutError("阶段agent观测时间无效或过期，停止自动部署")
        probabilities, latency_ms = self.phase_agent.predict(images, state)
        self._last_agent_poll = time.monotonic()
        if self.stop_event.is_set():
            return
        if time.monotonic() - reference > limit:
            raise TimeoutError("阶段agent推理后的观测已过期，停止自动部署")
        result = self.phase_gate.update(probabilities, reference)
        confirming = result.candidate_count > 0 and not result.changed
        if confirming and not getattr(self, "_agent_confirming", False):
            if not self.shadow:
                for side in self.controlled_sides:
                    self.arms[side].hold_current_position(duration=float(self.settings["trajectory_duration_s"]))
            self.phase_event("agent_confirmation_hold", phase=self.phase)
        self._agent_confirming = confirming
        smoothed = np.asarray(result.smoothed_probabilities)
        event = dict(phase=self.phase, predicted_phase=int(np.argmax(probabilities)),
                     raw_probabilities=np.asarray(probabilities).tolist(),
                     smoothed_probabilities=smoothed.tolist(),
                     observation_monotonic_s=reference, inference_ms=latency_ms,
                     candidate_duration_s=result.candidate_duration_s,
                     candidate_count=result.candidate_count, reason=result.reason)
        self.phase_event("agent_observation", **event)
        scores = ",".join(f"{p:.2f}" for p in smoothed)
        print(f"[阶段 {self.phase}/4] agent {latency_ms:.0f} ms，平滑概率[0,1,2,3,4,完成]=[{scores}]，"
              f"连续确认{result.candidate_count}次/{result.candidate_duration_s:.1f}s，{result.reason}", flush=True)
        if result.changed:
            if result.previous_phase != self.phase or result.phase != self.phase + 1:
                raise RuntimeError("阶段agent与动作阶段不一致，停止部署")
            from robot_control.phase_recording import AGENT_PHASE_BOUNDARIES
            self.phase_event("agent_transition", from_phase=self.phase, to_phase=result.phase,
                             boundary=AGENT_PHASE_BOUNDARIES[self.phase],
                             command="finish" if result.phase == 5 else "advance", **event)
            print(f"agent自动切换：阶段{self.phase} → "
                  f"{'任务完成' if result.phase == 5 else '阶段' + str(result.phase)}", flush=True)
            self._phase_advance_requested = True

    def run_policy(self) -> None:
        period = 1.0 / float(self.settings["control_hz"])
        chunk_size = int(self.settings["action_chunk_size"])
        transition_s = float(self.settings.get("policy_start_transition_s", 0))
        if not math.isfinite(transition_s) or not 0 <= transition_s <= 10:
            raise ValueError("policy_start_transition_s 必须在 0~10 秒")
        transition_started = None
        self._last_policy_targets = {}
        joint_trace = getattr(self, "joint_trace", None)
        phase = getattr(self, "phase", None)
        log_prefix = f"[阶段 {phase}/4] " if phase is not None else ""
        automatic = self.settings.get("auto_phases", False)
        generations = getattr(self, "_agent_generations", None) if automatic else None
        started = time.monotonic()
        max_run_seconds = self.settings["max_run_seconds"]
        deadline = None if max_run_seconds is None else started + float(max_run_seconds)
        command_count = 0
        scope = "影子模式" if self.shadow else ("左臂" if self.left_only else
                                             "右臂" if self.controlled_sides == ("right",) else "双臂")
        advance_on_enter = getattr(self, "_advance_on_enter", False)
        instruction = ("按 Enter 进入下一阶段，Ctrl+C 结束" if self.phase < 4 else
                       "按 Enter 结束，Ctrl+C 中止") if advance_on_enter else "按 Enter 或 Ctrl+C 停止"
        if automatic:
            instruction = "agent自动切换阶段；按 Enter 或 Ctrl+C 中止整次运行"
        instruction = getattr(self, "operator_instruction", instruction)
        print(f"{log_prefix}Pi0.5 已接管{scope}；{instruction}并保持当前位置。", flush=True)
        while not self.operator_stop_requested():
            if deadline is not None and time.monotonic() >= deadline:
                verb = "切换下一阶段" if advance_on_enter and self.phase < 4 else "停止 Pi0.5"
                if automatic:
                    verb = "停止自动部署并保持，不自动跳阶段"
                elif getattr(self, "phase_recording", None) is not None:
                    verb = "保持位置，等待人工确认"
                print(f"{log_prefix}达到本阶段最大运行时间，{verb}。", flush=True)
                break
            self.runtime_ready()
            images, generations, state, reference = self.synchronized_observation(generations)
            policy_skew_ms = getattr(self.camera, "last_snapshot_skew_ms", 0)
            if automatic:
                self._agent_generations = generations
                self.update_phase_agent(images, state, reference)
                if self.operator_stop_requested() or (deadline is not None and time.monotonic() >= deadline):
                    break
                if self._agent_confirming:
                    sleep_time = self.settings["phase_agent"]["poll_interval_s"]
                    if deadline is not None:
                        sleep_time = min(sleep_time, max(0, deadline - time.monotonic()))
                    time.sleep(sleep_time)
                    continue
            with_depth = self.settings.get('with_depth', False)
            use_timing = with_depth or self.settings.get('latency_compensation', False)
            observation = {
                "observation/image": images["cam0"],
                "observation/left_wrist_image": images["cam1"],
                "observation/right_wrist_image": images["cam2"],
                "observation/state": state,
                "prompt": self.settings["prompt"],
            }
            if self.settings.get("with_depth"):
                observation.update({
                    "observation/depth_image": images["cam0_depth"],
                    "observation/depth_valid": np.True_,
                    "observation/left_wrist_valid": np.bool_(self.settings.get("left_wrist_valid", True)),
                })
            actions, inference_seconds = self.policy.infer(observation)
            if len(actions) < chunk_size:
                raise ValueError(f"Pi0.5 仅返回 {len(actions)} 步，少于 action_chunk_size={chunk_size}")
            if automatic and time.monotonic() - reference > self.settings["phase_agent"]["max_observation_age_s"]:
                print(f"{log_prefix}动作推理后观测过期，丢弃本轮动作并刷新。", flush=True)
                continue
            if use_timing and math.ceil((time.monotonic() - reference) / period) + chunk_size > len(actions):
                # First inference can compile for seconds. Discard it; never execute expired targets.
                print(f"{log_prefix}本次预测不足以覆盖当前动作段，丢弃并重新获取同步观测。", flush=True)
                continue
            next_tick = time.monotonic()
            action_index = -1
            for chunk_index, action in enumerate(actions[:chunk_size]):
                if (deadline is not None and time.monotonic() >= deadline) or self.operator_stop_requested():
                    break
                if automatic:
                    agent = self.settings["phase_agent"]
                    if time.monotonic() - self._last_agent_poll >= agent["poll_interval_s"]:
                        agent_images, generations, agent_state, agent_reference = self.synchronized_observation(generations)
                        self._agent_generations = generations
                        self.update_phase_agent(agent_images, agent_state, agent_reference)
                        if (self.operator_stop_requested() or self._agent_confirming
                                or (deadline is not None and time.monotonic() >= deadline)):
                            break
                    if time.monotonic() - reference > agent["max_observation_age_s"]:
                        print(f"{log_prefix}当前动作观测过期，刷新动作预测。", flush=True)
                        break
                snapshots = self.runtime_ready()
                self.camera.assert_fresh()
                if use_timing:
                    action_index = current_action_index(reference, time.monotonic(),
                                                        self.settings['control_hz'], action_index, len(actions))
                    action = actions[action_index]
                targets = {}
                clipped = []
                blend = 1.0
                if transition_s:
                    now = time.monotonic()
                    if transition_started is None:
                        transition_started = now
                    t = min(1.0, (now - transition_started) / transition_s)
                    blend = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
                for side, section in (("left", LEFT_ARM), ("right", RIGHT_ARM)):
                    if side not in self.controlled_sides:
                        continue
                    target, was_clipped = bounded_arm_target(
                        action[section], snapshots[side]["joint_positions"],
                        self.settings["max_arm_step_deg"], self.arms[side].config.joint_limit_deg,
                    )
                    if blend < 1.0:
                        current = snapshots[side]["joint_positions"]
                        target = [a + blend * (b - a) for a, b in zip(current, target)]
                    targets[side] = target
                    if was_clipped:
                        clipped.append(side)
                for side, target in targets.items():
                    sent_at = time.monotonic() if joint_trace is not None else None
                    self.arms[side].publish_joint_stream_target(
                        target, duration=float(self.settings["trajectory_duration_s"])
                    )
                    self._last_policy_targets[side] = list(target)
                    if joint_trace is not None:
                        section = LEFT_ARM if side == "left" else RIGHT_ARM
                        joint_trace(side, sent_at, action[section], target,
                                    action_index if use_timing else chunk_index,
                                    inference_seconds, float(self.settings["trajectory_duration_s"]))
                command_count += 1
                if clipped:
                    print(f"{log_prefix}动作 {command_count}: 已限幅 {'/'.join(clipped)}", flush=True)
                next_tick += period
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    print(f"{log_prefix}控制周期 overrun {-delay * 1000:.1f} ms", flush=True)
                    next_tick = time.monotonic()
            verb = '已检查' if self.shadow else '已发送'
            print(f"{log_prefix}推理 {inference_seconds * 1000:.1f} ms，{verb} {command_count} 个{scope}目标", flush=True)
            if use_timing:
                print(f"{log_prefix}同步观测年龄 {(time.monotonic() - reference) * 1000:.0f} ms，"
                      f"帧间偏差 {policy_skew_ms:.0f} ms，"
                      f"执行至预测动作索引 {action_index}", flush=True)


def self_check() -> None:
    action = np.radians([3, -3, 0, 0, 0, 0, -4, 4, 0, 0, 0, 0])
    left, left_clipped = bounded_arm_target(action[LEFT_ARM], [0] * 6, 1, 360)
    right, right_clipped = bounded_arm_target(action[RIGHT_ARM], [0] * 6, 1, 360)
    assert left[:2] == [1.0, -1.0] and right[:2] == [-1.0, 1.0]
    assert left_clipped and right_clipped
    print("Lemon Pi0.5 deployment self-check passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "robot_control/config/lemon_pi05_deploy.yaml")
    parser.add_argument("--execute", action="store_true", help="允许向真机发送动作")
    parser.add_argument("--shadow", action="store_true", help="连接真实观察并推理，但不发送 UR/O30 指令")
    parser.add_argument("--run-pickup", action="store_true", help="执行旧版右臂回 Home 和抓铲流程")
    parser.add_argument("--left-only", action="store_true", help="仅执行模型的左臂动作")
    parser.add_argument("--phase", type=int, choices=range(5), help="2250 模型任务阶段 0–4")
    parser.add_argument("--all-phases", action="store_true", help="依次执行阶段 0–4，每阶段最多运行配置时长")
    parser.add_argument("--auto-phases", action="store_true", help="由六状态agent和时序约束自动切换；需配置phase_agent")
    parser.add_argument("--mask-right-wrist", action="store_true", help="不订阅右手相机；要求推理服务也启用右手视觉遮罩")
    parser.add_argument("--record-dir", type=Path, help="录制 rosbag 和阶段事件；需 --all-phases 或 --auto-phases")
    parser.add_argument("--trace-dir", type=Path, help="记录模型关节角/下发目标/真实反馈并绘图；需 --execute")
    parser.add_argument("--yes", action="store_true", help="跳过终端 RUN 确认")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--camera-check", action="store_true", help="只检查相机输入，不连接 UR/O30 或推理服务")
    args = parser.parse_args()
    if args.trace_dir and (not args.execute or args.shadow):
        parser.error("--trace-dir 需要 --execute；影子模式不能验证机械臂跟踪")
    if args.record_dir and (not (args.all_phases or args.auto_phases) or not (args.execute or args.shadow) or not sys.stdin.isatty()):
        parser.error("--record-dir 需要交互终端、--all-phases/--auto-phases 以及 --execute 或 --shadow")
    if args.shadow and (args.execute or args.left_only or args.run_pickup):
        parser.error("--shadow 不能与 --execute/--left-only/--run-pickup 同时使用")
    if args.left_only and args.run_pickup:
        parser.error("--left-only 不能与 --run-pickup 同时使用")
    if args.self_check:
        self_check()
        return
    settings = load_settings(args.config.expanduser().resolve())
    settings["mask_right_wrist"] = args.mask_right_wrist or settings.get("mask_right_wrist", False)
    settings["auto_phases"] = args.auto_phases
    if args.auto_phases and ("phase_agent" not in settings or not settings.get("latency_compensation")):
        parser.error("--auto-phases 需要phase_agent配置和latency_compensation")
    tasks_path = settings.get("phase_tasks_file")
    if tasks_path:
        if sum((args.all_phases, args.auto_phases, args.phase is not None)) != 1:
            parser.error("请指定 --phase 0–4、--all-phases 或 --auto-phases，三者只能选一个")
        if args.left_only or args.run_pickup:
            parser.error("阶段部署不支持 --left-only/--run-pickup")
        selected_phase = 0 if args.all_phases or args.auto_phases else args.phase
        settings["prompt"] = phase_prompt(Path(tasks_path), selected_phase)
        print(f"阶段 {selected_phase}: {settings['prompt']}", flush=True)
    elif args.phase is not None or args.all_phases or args.auto_phases:
        parser.error("当前配置没有 phase_tasks_file")
    if args.camera_check:
        if args.execute or args.shadow or args.run_pickup:
            parser.error("--camera-check 不能与机器人部署选项同时使用")
        camera = RgbCameras(settings)
        try:
            images, _ = camera.snapshot(timeout_s=settings["camera_startup_timeout_s"])
            camera.assert_fresh()
            for name, image in images.items():
                suffix = "（屏蔽占位图，未订阅）" if name == "cam2" and settings.get("mask_right_wrist") else ""
                print(f"{name}: {image.shape} {image.dtype}{suffix}")
            if "cam0_depth" in images:
                print(f"10–100 cm 有效深度像素：{np.mean(images['cam0_depth'][..., 0] > 0):.1%}")
                print(f"同步观测年龄：{camera.last_snapshot_age_ms:.0f} ms；"
                      f"帧间最大偏差：{camera.last_snapshot_skew_ms:.0f} ms")
        finally:
            camera.close()
        return
    if not args.execute and not args.shadow:
        from robot_control.action_library import ActionLibrary
        from robot_control.config import load_config

        load_config(settings["robot_config"])
        library = ActionLibrary(settings["action_library"])
        library.combined_points(settings["right_pickup_action"])
        print("Pi0.5 静态部署检查通过；加入 --execute 才会连接并运动真机。")
        return
    if args.execute and not args.yes:
        answer = input(
            "即将从当前姿态运行 Pi0.5；默认不回 Home、不重新抓铲。"
            "确认工作区无人且急停可用，输入 RUN："
        )
        if answer.strip() != "RUN":
            raise SystemExit("未确认，部署取消")
    deployment = Pi05Deployment(settings, run_pickup=args.run_pickup, left_only=args.left_only,
                                right_only=args.phase is not None and args.phase > 0, shadow=args.shadow)
    deployment.phase = selected_phase if tasks_path else None
    signal.signal(signal.SIGINT, lambda *_: deployment.stop_event.set())
    signal.signal(signal.SIGTERM, lambda *_: deployment.stop_event.set())
    joint_trace = None
    try:
        deployment.connect()
        if args.trace_dir:
            from compare_pi05_joints import JointTrace
            joint_trace = JointTrace(args.trace_dir, deployment.arms, settings, deployment.policy.metadata)
            joint_trace.start()
            deployment.joint_trace = joint_trace.command
            print(f"关节对比记录：{joint_trace.root}", flush=True)
        if args.record_dir:
            deployment.start_phase_recording(args.record_dir.expanduser().resolve())
        deployment.prepare()
        if args.all_phases or args.auto_phases:
            deployment.run_phases(Path(tasks_path))
        else:
            deployment.run_policy()
    except BaseException as exc:
        deployment.recording_failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            if joint_trace is not None:
                joint_trace.stop()
        finally:
            try:
                deployment.close()
            finally:
                if joint_trace is not None:
                    try:
                        joint_trace.report(failure=deployment.recording_failure)
                    except Exception as exc:
                        print(f"关节绘图失败，CSV 已保留在 {joint_trace.root}：{exc}", file=sys.stderr)


if __name__ == "__main__":
    main()

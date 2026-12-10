"""Rosbag2 collection support for the UR/GELLO lemon-and-shovel task.

The recorder deliberately stores the original ROS messages.  Synchronisation,
point-cloud projection and Zarr conversion stay downstream, just like the
reference bags in ``/home/descfly/Desktop/51-53.``.
"""

from __future__ import annotations

import json
import os
import re
import signal
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


# Keep the camera part of the contract identical to the reference bags.  The
# arm and hand topics are the topics emitted by this repository's UR/O30 stack.
DEFAULT_COLLECTION_TOPICS: tuple[str, ...] = (
    "/cam0/depth/image_raw",
    "/cam0/depth/points",
    "/cam0/depth/camera_info",
    "/cam0/color/image_raw",
    "/cam0/color/camera_info",
    "/cam1/color/image_raw",
    "/cam1/color/camera_info",
    "/cam2/color/image_raw",
    "/cam2/color/camera_info",
    "/left/joint_states",
    "/right/joint_states",
    "/left/scaled_joint_trajectory_controller/joint_trajectory",
    "/right/scaled_joint_trajectory_controller/joint_trajectory",
    "/cb_left_hand_state",
    "/cb_left_hand_control_cmd",
    "/cb_right_hand_state",
    "/cb_right_hand_control_cmd",
    "/teleop/arm_command_status",
    "/teleop/wuji/telemetry_status",
)

TOPIC_CONTRACT = {
    "cam0": {
        "topic": "/cam0/color/image_raw",
        "type": "sensor_msgs/msg/Image",
        "semantic": "head_rgb",
        "required": True,
    },
    "cam0_depth": {
        "topic": "/cam0/depth/image_raw",
        "type": "sensor_msgs/msg/Image",
        "semantic": "head_depth_for_point_cloud",
        "required": True,
    },
    "cam0_point_cloud": {
        "topic": "/cam0/depth/points",
        "type": "sensor_msgs/msg/PointCloud2",
        "semantic": "head_point_cloud",
        "required": True,
    },
    "cam0_camera_info": {
        "topic": "/cam0/depth/camera_info",
        "type": "sensor_msgs/msg/CameraInfo",
        "semantic": "head_depth_intrinsics",
        "required": True,
    },
    "cam0_color_camera_info": {
        "topic": "/cam0/color/camera_info",
        "type": "sensor_msgs/msg/CameraInfo",
        "semantic": "head_rgb_intrinsics",
        "required": True,
    },
    "cam1": {
        "topic": "/cam1/color/image_raw",
        "type": "sensor_msgs/msg/Image",
        "semantic": "left_wrist_rgb",
        "required": True,
    },
    "cam1_camera_info": {
        "topic": "/cam1/color/camera_info",
        "type": "sensor_msgs/msg/CameraInfo",
        "semantic": "left_wrist_rgb_intrinsics",
        "required": True,
    },
    "cam2": {
        "topic": "/cam2/color/image_raw",
        "type": "sensor_msgs/msg/Image",
        "semantic": "right_wrist_rgb",
        "required": True,
    },
    "cam2_camera_info": {
        "topic": "/cam2/color/camera_info",
        "type": "sensor_msgs/msg/CameraInfo",
        "semantic": "right_wrist_rgb_intrinsics",
        "required": True,
    },
    "left_arm_state": {
        "topic": "/left/joint_states",
        "type": "sensor_msgs/msg/JointState",
        "semantic": "left_ur_actual_state",
        "required": True,
    },
    "right_arm_state": {
        "topic": "/right/joint_states",
        "type": "sensor_msgs/msg/JointState",
        "semantic": "right_ur_actual_state",
        "required": True,
    },
    "left_arm_action": {
        "topic": "/left/scaled_joint_trajectory_controller/joint_trajectory",
        "type": "trajectory_msgs/msg/JointTrajectory",
        "semantic": "left_ur_absolute_target",
        "required": True,
    },
    "right_arm_action": {
        "topic": "/right/scaled_joint_trajectory_controller/joint_trajectory",
        "type": "trajectory_msgs/msg/JointTrajectory",
        "semantic": "right_ur_absolute_target",
        "required": True,
    },
    "left_hand_state": {
        "topic": "/cb_left_hand_state",
        "type": "sensor_msgs/msg/JointState",
        "semantic": "left_o30_actual_state",
        "required": True,
    },
    "right_hand_state": {
        "topic": "/cb_right_hand_state",
        "type": "sensor_msgs/msg/JointState",
        "semantic": "right_o30_actual_state",
        "required": True,
    },
    "left_hand_action": {
        "topic": "/cb_left_hand_control_cmd",
        "type": "sensor_msgs/msg/JointState",
        "semantic": "left_o30_command_optional_preplanned_motion",
        "required": False,
    },
    "right_hand_action": {
        "topic": "/cb_right_hand_control_cmd",
        "type": "sensor_msgs/msg/JointState",
        "semantic": "right_o30_command_optional_preplanned_motion",
        "required": False,
    },
    "arm_command_status": {
        "topic": "/teleop/arm_command_status",
        "type": "teleop_interfaces/msg/ArmCommandStatus",
        "semantic": "ur_command_acceptance_and_faults",
        "required": True,
    },
    "hand_telemetry_status": {
        "topic": "/teleop/wuji/telemetry_status",
        "type": "teleop_interfaces/msg/HandTelemetryStatus",
        "semantic": "o30_connection_and_engagement_health",
        "required": True,
    },
}

# Fixed site motion used before a demonstration starts.  Six-value entries are
# UR joint targets in degrees; twenty-value entries are O30 positions (0..255).
# The action-library entry ``hand1`` mirrors these values when it is present.
HARDCODED_SHOVEL_PICKUP_POINTS: tuple[tuple[float, ...], ...] = (
    (37.537630, -130.229586, 129.056087, 360-178.453890, -92.135417, -94.509345),
    (14.774328, -98.086879, 113.302173, 360-197.078887, -62.233696, -78.541237),
    (0, 134, 166, 185, 185, 43, 0, 255, 255, 255, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0),
    (0, 131, 153, 170, 176, 46, 255, 255, 253, 255, 255, 255, 255, 243, 255, 255, 148, 92, 118, 217),
    (27.921354, -93.855522, 122.008971, 360-209.755555, -75.453964, -78.964818),
    (-9.445459, -96.918316, 120.894721, 360-211.614459, -33.915048, 6.210336),
)


def next_episode_path(root: str | Path) -> Path:
    """Return the next ``episodeN`` path without creating it."""

    parent = Path(root).expanduser()
    numbers = []
    if parent.exists():
        for child in parent.iterdir():
            match = re.fullmatch(r"episode(\d+)", child.name)
            if match:
                numbers.append(int(match.group(1)))
    return parent / f"episode{max(numbers, default=0) + 1}"


def build_rosbag_record_command(
    output_path: str | Path,
    topics: Iterable[str] = DEFAULT_COLLECTION_TOPICS,
    *, storage_preset_profile: str = "none",
    max_cache_size: int = 0,
    polling_interval_ms: int = 0,
) -> list[str]:
    """Build a shell-free rosbag2 command suitable for ``subprocess.Popen``."""

    normalized = []
    for topic in topics:
        value = str(topic).strip()
        if value and value not in normalized:
            normalized.append(value)
    if not normalized:
        raise ValueError("至少需要一个 ROS 话题")
    if storage_preset_profile not in {"none", "resilient"}:
        raise ValueError("不支持的 sqlite3 storage preset")
    storage_options = (["--storage-preset-profile", storage_preset_profile]
                       if storage_preset_profile != "none" else [])
    if max_cache_size < 0 or polling_interval_ms < 0:
        raise ValueError('录制缓存和发现间隔不能为负数')
    performance_options = []
    if max_cache_size:
        performance_options += ['--max-cache-size', str(max_cache_size)]
    if polling_interval_ms:
        performance_options += ['--polling-interval', str(polling_interval_ms)]
    return ["ros2", "bag", "record", "--storage", "sqlite3", *storage_options, *performance_options,
            "-o", str(output_path), "--topics", *normalized]


@dataclass(frozen=True)
class CollectionInfo:
    path: Path
    started_at_ns: int
    task: str
    profile_id: str | None = None


class RosbagCollectionRecorder:
    """Own one rosbag2 process and its collection contract JSON."""

    def __init__(self, *, topics: Sequence[str] = DEFAULT_COLLECTION_TOPICS,
                 storage_preset_profile: str = "none", recording_options: dict | None = None):
        self.recording_options = dict(recording_options or {})
        for key in ('max_cache_size', 'polling_interval_ms', 'settle_seconds', 'min_free_gb', 'stop_free_gb'):
            value = self.recording_options.get(key, 0)
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f'无效录制配置：{key}')
        excluded = self.recording_options.get('excluded_topics', [])
        if not isinstance(excluded, list) or any(t not in topics for t in excluded):
            raise ValueError('排除的话题必须属于原始录制话题列表')
        self.topics = tuple(str(topic) for topic in topics if topic not in excluded)
        self.storage_preset_profile = storage_preset_profile
        self.process: subprocess.Popen[bytes] | None = None
        self.info: CollectionInfo | None = None
        self.last_path: Path | None = None
        self.last_output = ""
        self._log_path: Path | None = None
        self._log_stream = None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    @property
    def ready_at_ns(self) -> int | None:
        settle = self.recording_options.get('settle_seconds', 0)
        if not settle:
            return self.info.started_at_ns if self.info else None
        output = self.last_output
        if self._log_path is not None and self._log_path.exists():
            output = self._log_path.read_text(errors='replace')
        match = re.search(r'\[(\d+)\.(\d+)\].*All requested topics are subscribed', output)
        if not match:
            return None
        return int(match[1]) * 1_000_000_000 + int(match[2].ljust(9, '0')[:9]) + int(settle * 1e9)

    @property
    def ready(self) -> bool:
        ready_at = self.ready_at_ns
        return ready_at is not None and time.time_ns() >= ready_at

    @property
    def disk_low(self) -> bool:
        return bool(self.info and shutil.disk_usage(self.info.path.parent).free < self.recording_options.get('stop_free_gb', 0) * 1e9)

    def start(self, root: str | Path, *, task: str = "shovel_lemon_slice_to_cup",
              profile_id: str | None = None) -> CollectionInfo:
        if self.running:
            raise RuntimeError("已有 rosbag 采集正在进行")
        path = next_episode_path(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(path.parent).free < self.recording_options.get('min_free_gb', 0) * 1e9:
            raise OSError('磁盘可用空间不足，禁止开始新采集；请等待后台清理')
        if path.exists():
            raise FileExistsError(f"采集目录已存在：{path}")
        started_at_ns = time.time_ns()
        command = build_rosbag_record_command(path, self.topics,
                                             storage_preset_profile=self.storage_preset_profile,
                                             max_cache_size=int(self.recording_options.get('max_cache_size', 0)),
                                             polling_interval_ms=int(self.recording_options.get('polling_interval_ms', 0)))
        self.last_output = ''
        log_fd, log_name = tempfile.mkstemp(prefix="ur_rosbag_", suffix=".log")
        os.close(log_fd)
        self._log_path = Path(log_name)
        self._log_stream = self._log_path.open("wb")
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=self._log_stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception:
            self._log_stream.close()
            self._log_stream = None
            if self._log_path is not None:
                self._log_path.unlink(missing_ok=True)
                self._log_path = None
            self.process = None
            raise
        self.info = CollectionInfo(path=path, started_at_ns=started_at_ns, task=task,
                                   profile_id=profile_id)
        # rosbag2 requires the output directory not to exist when it starts.
        # Write collection_state.json during stop, after rosbag2 has created
        # the directory; creating it here makes rosbag2 exit with code 1.
        return self.info

    def stop(
        self,
        *,
        failure: str | None = None,
        quality: str | None = None,
        timeout: float = 8.0,
    ) -> Path | None:
        if self.process is None or self.info is None:
            return None
        process = self.process
        info = self.info
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGINT)
                process.wait(timeout=timeout)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=2.0)
        returncode = process.returncode
        if not isinstance(returncode, int):
            returncode = None
        if self._log_stream is not None:
            self._log_stream.close()
            self._log_stream = None
        if self._log_path is not None and self._log_path.exists():
            self.last_output = self._log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
        if self.last_output.strip() and failure:
            tail = self.last_output.strip().splitlines()[-8:]
            failure = f"{failure}；rosbag 输出：{' | '.join(tail)}"
        self._write_state(
            finalized=True,
            failure=failure,
            quality=quality,
            returncode=returncode,
        )
        if self._log_path is not None and self._log_path.exists():
            info.path.mkdir(parents=True, exist_ok=True)
            (info.path / "rosbag_record.log").write_text(self.last_output, encoding="utf-8")
            self._log_path.unlink(missing_ok=True)
            self._log_path = None
        self.process = None
        self.info = None
        self.last_path = info.path
        return info.path

    def discard(self, path: str | Path | None = None) -> Path | None:
        """Delete one finalized episode after an operator explicitly rejects it."""

        if self.running or self.info is not None:
            raise RuntimeError("请先停止 rosbag，再放弃该 episode")
        target = Path(path or self.last_path or "").expanduser()
        if not re.fullmatch(r"episode\d+", target.name):
            raise ValueError(f"拒绝删除非 episode 目录：{target}")
        if not target.is_dir() or not (target / "collection_state.json").is_file():
            raise FileNotFoundError(f"episode 目录或 collection_state.json 不存在：{target}")
        shutil.rmtree(target)
        if self.last_path == target:
            self.last_path = None
        return target

    def update_quality(self, path: str | Path, quality: str) -> Path:
        """Change the label of a finalized episode without touching its bag."""

        if quality not in {"excellent", "general"}:
            raise ValueError(f"未知数据质量：{quality}")
        target = Path(path).expanduser()
        state_path = target / "collection_state.json"
        if self.running or self.info is not None:
            raise RuntimeError("请先停止 rosbag，再修改 episode 评价")
        if not target.is_dir() or not state_path.is_file():
            raise FileNotFoundError(f"episode 目录或 collection_state.json 不存在：{target}")
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        payload["quality"] = quality
        payload["updated_at_ns"] = time.time_ns()
        temporary = target / ".collection_state.json.tmp"
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, state_path)
        self.last_path = target
        return target

    def _write_state(
        self,
        *,
        finalized: bool,
        failure: str | None = None,
        quality: str | None = None,
        returncode: int | None = None,
    ) -> None:
        assert self.info is not None
        info = self.info
        topics = {key: dict(value) for key, value in TOPIC_CONTRACT.items()}
        for contract in topics.values():
            contract.setdefault("min_frequency_hz", 10.0)
            contract.setdefault("max_gap_ms", 150.0)
            if contract['topic'] not in self.topics:
                contract['required'] = False
        payload: dict[str, object] = {
            "bag_contract_version": 1,
            "state": "finalized" if finalized else "recording",
            "finalized": finalized,
            "source_bag": str(info.path),
            "task": info.task,
            "teleoperator": "gello",
            "timestamp_policy": "preserve_source_header_and_bag_receive_time",
            "started_at_ns": info.started_at_ns,
            "updated_at_ns": time.time_ns(),
            "failures": [],
            "boundary_warnings": [],
            "calibration_ids": {
                "cameras": "configure from the deployed Gemini calibration",
                "hands": "robot_control/config/ur_dual_arm_debug.yaml",
                "left_arm": "robot_control/config/ur_dual_arm_debug.yaml",
                "right_arm": "robot_control/config/ur_dual_arm_debug.yaml",
            },
            "topics": topics,
            "source_topic_contract": topics,
            "device_identities": {
                "cam0_semantic": "head",
                "cam0_model": "Orbbec Gemini 435Le",
                "cam1_semantic": "left_wrist",
                "cam2_semantic": "right_wrist",
                "workcell": "ur_gello",
            },
            "control_config_id": "ur-dual-gello-ui-v1",
            "action_semantics": (
                "UR actual joint feedback is state; controller trajectory topics are arm "
                "action sources; O30 motion is preplanned and control_cmd topics are optional"
            ),
            "validation_policy": "raw_recording_not_validated",
            "camera_policy": {
                "head_rgb": "archive original RGB",
                "head_depth": "retain raw depth for downstream XYZ conversion",
                "head_point_cloud": "archive original PointCloud2 when published",
                "wrist_rgb": "archive original RGB",
            },
        }
        if info.profile_id is not None:
            payload["collection_profile_id"] = info.profile_id
        payload['recording_options'] = self.recording_options
        ready_at = self.ready_at_ns
        if self.recording_options.get('settle_seconds', 0):
            payload['recording_ready_at_ns'] = ready_at
            if ready_at is not None and time.time_ns() > ready_at:
                payload['validation_report'] = {'source_effective_start_time_ns': ready_at,
                                                'source_effective_end_time_ns': time.time_ns()}
            elif finalized and not failure:
                failure = '录制在全部话题订阅预热完成前结束'
        if '/cam0/depth/points' not in self.topics:
            payload['camera_policy']['head_point_cloud'] = 'not recorded; reconstruct from raw depth and intrinsics'
        if failure:
            payload["failures"] = [failure]
        if quality is not None:
            if quality not in {"excellent", "general"}:
                raise ValueError(f"未知数据质量：{quality}")
            payload["quality"] = quality
        if returncode is not None:
            payload["rosbag_returncode"] = returncode
        info.path.mkdir(parents=True, exist_ok=True)
        temporary = info.path / ".collection_state.json.tmp"
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, info.path / "collection_state.json")


__all__ = [
    "CollectionInfo",
    "DEFAULT_COLLECTION_TOPICS",
    "HARDCODED_SHOVEL_PICKUP_POINTS",
    "RosbagCollectionRecorder",
    "TOPIC_CONTRACT",
    "build_rosbag_record_command",
    "next_episode_path",
]

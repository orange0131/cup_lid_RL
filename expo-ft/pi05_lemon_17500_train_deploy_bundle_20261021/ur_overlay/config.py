"""UR 机械臂与 Linker Hand 配置文件加载和校验。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ArmConfig:
    type: str = "ur"
    ip: str = "172.16.0.8"
    robot_type: str = "ur5e"
    dashboard_port: int = 29999
    dashboard_timeout: float = 2.0
    joint_state_topic: str = "/joint_states"
    trajectory_action: str = "/scaled_joint_trajectory_controller/follow_joint_trajectory"
    robot_program_running_topic: str = "/io_and_status_controller/robot_program_running"
    speed_scaling_topic: str = "/speed_scaling_state_broadcaster/speed_scaling"
    resend_robot_program_service: str = "/io_and_status_controller/resend_robot_program"
    reverse_port: Optional[int] = None
    joint_prefix: str = ""
    dashboard_client_node: str = "/dashboard_client"
    node_name: Optional[str] = None
    state_timeout: float = 2.0
    steady_velocity_rad_s: float = 0.01
    goal_tolerance_deg: float = 1.0
    joint_limit_deg: float = 360.0
    min_trajectory_duration: float = 1.0


@dataclass(frozen=True)
class HandConfig:
    type: str = "linker_hand_o30"
    side: str = "right"
    model: str = "O30"
    comm_type: str = "libcanbus"
    canfd_device: int = 0
    channel: str = "can0"
    bitrate: int = 1000000
    dbitrate: int = 5000000
    auto_setup: bool = True
    frame_id: Optional[int] = None
    is_touch: bool = False
    node_name: Optional[str] = None
    state_timeout: float = 1.0
    ros_python: str = "/usr/bin/python3"


@dataclass(frozen=True)
class PairConfig:
    name: str
    enabled: bool
    arm: ArmConfig
    hand: HandConfig
    plan: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RobotSystemConfig:
    pairs: List[PairConfig]
    ros_domain_id: Optional[int] = None
    startup_timeout: float = 30.0
    action_timeout: float = 60.0

    def pair(self, name: str) -> PairConfig:
        for item in self.pairs:
            if item.name == name:
                return item
        raise KeyError(f"配置中不存在 pair: {name}")


def _load_mapping(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        value = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("读取 YAML 需要 PyYAML，请安装 python3-yaml") from exc
        value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError("配置根节点必须是对象/映射")
    return value


def _required(mapping: Dict[str, Any], key: str, prefix: str) -> Any:
    if key not in mapping:
        raise ValueError(f"缺少配置项: {prefix}.{key}")
    return mapping[key]


def _parse_pair(raw: Dict[str, Any], index: int) -> PairConfig:
    prefix = f"pairs[{index}]"
    name = str(_required(raw, "name", prefix))
    arm_raw = _required(raw, "arm", prefix)
    hand_raw = _required(raw, "hand", prefix)
    if not isinstance(arm_raw, dict) or not isinstance(hand_raw, dict):
        raise ValueError(f"{prefix}.arm 和 {prefix}.hand 必须是对象")

    arm = ArmConfig(
        type=str(arm_raw.get("type", "ur")).lower(),
        ip=str(_required(arm_raw, "ip", f"{prefix}.arm")),
        robot_type=str(arm_raw.get("robot_type", "ur5e")).lower(),
        dashboard_port=int(arm_raw.get("dashboard_port", 29999)),
        dashboard_timeout=float(arm_raw.get("dashboard_timeout", 2.0)),
        joint_state_topic=str(arm_raw.get("joint_state_topic", "/joint_states")),
        trajectory_action=str(
            arm_raw.get(
                "trajectory_action",
                "/scaled_joint_trajectory_controller/follow_joint_trajectory",
            )
        ),
        robot_program_running_topic=str(
            arm_raw.get(
                "robot_program_running_topic",
                "/io_and_status_controller/robot_program_running",
            )
        ),
        speed_scaling_topic=str(
            arm_raw.get(
                "speed_scaling_topic",
                "/speed_scaling_state_broadcaster/speed_scaling",
            )
        ),
        resend_robot_program_service=str(
            arm_raw.get(
                "resend_robot_program_service",
                "/io_and_status_controller/resend_robot_program",
            )
        ),
        reverse_port=(None if arm_raw.get("reverse_port") is None
                      else int(arm_raw["reverse_port"])),
        joint_prefix=str(arm_raw.get("joint_prefix", "")),
        dashboard_client_node=str(
            arm_raw.get("dashboard_client_node", "/dashboard_client")
        ),
        node_name=arm_raw.get("node_name"),
        state_timeout=float(arm_raw.get("state_timeout", 2.0)),
        steady_velocity_rad_s=float(arm_raw.get("steady_velocity_rad_s", 0.01)),
        goal_tolerance_deg=float(arm_raw.get("goal_tolerance_deg", 1.0)),
        joint_limit_deg=float(arm_raw.get("joint_limit_deg", 360.0)),
        min_trajectory_duration=float(arm_raw.get("min_trajectory_duration", 1.0)),
    )
    side = str(hand_raw.get("side", "right")).lower()
    model = str(hand_raw.get("model", "O30")).upper()
    comm_type = str(hand_raw.get("comm_type", "libcanbus")).lower()
    if side not in {"left", "right"}:
        raise ValueError(f"{prefix}.hand.side 必须为 left 或 right")
    if model != "O30":
        raise ValueError(f"当前封装只支持 O30，收到: {model}")
    if comm_type not in {"libcanbus", "socketcan"}:
        raise ValueError("hand.comm_type 必须为 libcanbus 或 socketcan")
    frame_id = hand_raw.get("frame_id")
    if frame_id is not None:
        frame_id = int(frame_id)
        if not 1 <= frame_id <= 0x3FE:
            raise ValueError(f"{prefix}.hand.frame_id 超出 11 位标准帧范围")
    hand = HandConfig(
        type=str(hand_raw.get("type", "linker_hand_o30")),
        side=side,
        model=model,
        comm_type=comm_type,
        canfd_device=int(hand_raw.get("canfd_device", 0)),
        channel=str(hand_raw.get("channel", "can0")),
        bitrate=int(hand_raw.get("bitrate", 1000000)),
        dbitrate=int(hand_raw.get("dbitrate", 5000000)),
        auto_setup=bool(hand_raw.get("auto_setup", True)),
        frame_id=frame_id,
        is_touch=bool(hand_raw.get("is_touch", False)),
        node_name=hand_raw.get("node_name"),
        state_timeout=float(hand_raw.get("state_timeout", 1.0)),
        ros_python=str(hand_raw.get("ros_python", "/usr/bin/python3")),
    )
    if hand.comm_type == "socketcan" and not hand.channel.strip():
        raise ValueError(f"{prefix}.hand.channel 不能为空")
    if hand.bitrate <= 0 or hand.dbitrate <= 0:
        raise ValueError(f"{prefix}.hand 的 bitrate/dbitrate 必须大于 0")
    if arm.ip.strip() == "":
        raise ValueError(f"{prefix}.arm.ip 不能为空")
    ros_names = (
        arm.joint_state_topic,
        arm.trajectory_action,
        arm.robot_program_running_topic,
        arm.speed_scaling_topic,
        arm.resend_robot_program_service,
    )
    if not all(name.startswith("/") for name in ros_names):
        raise ValueError(
            f"{prefix}.arm 的 topic、action 和 service 必须是绝对 ROS 名称"
        )
    if not arm.dashboard_client_node.startswith("/"):
        raise ValueError(f"{prefix}.arm.dashboard_client_node 必须是绝对 ROS 节点名")
    if arm.type != "ur":
        raise ValueError(f"{prefix}.arm.type 必须为 ur")
    supported_ur_types = {
        "ur3", "ur5", "ur10", "ur3e", "ur5e", "ur7e", "ur10e", "ur12e",
        "ur16e", "ur8long", "ur15", "ur18", "ur20", "ur30",
    }
    if arm.robot_type not in supported_ur_types:
        raise ValueError(f"{prefix}.arm.robot_type 不受官方驱动支持：{arm.robot_type}")
    if arm.dashboard_port <= 0 or arm.dashboard_timeout <= 0 or arm.state_timeout <= 0:
        raise ValueError(f"{prefix}.arm 的端口和超时必须大于 0")
    if min(
        arm.steady_velocity_rad_s,
        arm.goal_tolerance_deg,
        arm.joint_limit_deg,
        arm.min_trajectory_duration,
    ) <= 0:
        raise ValueError(f"{prefix}.arm 的速度阈值、容差、限位和轨迹时长必须大于 0")
    return PairConfig(
        name=name,
        enabled=bool(raw.get("enabled", True)),
        arm=arm,
        hand=hand,
        plan=dict(raw.get("plan", {})),
    )


def load_config(path: str | Path) -> RobotSystemConfig:
    """加载并校验系统配置。"""
    config_path = Path(path).expanduser().resolve()
    raw = _load_mapping(config_path)
    system_raw = raw.get("system", {})
    if not isinstance(system_raw, dict):
        raise ValueError("system 必须是对象")
    pairs_raw = raw.get("pairs")
    if not isinstance(pairs_raw, list) or not pairs_raw:
        raise ValueError("pairs 必须是非空数组")
    pairs = [_parse_pair(item, i) for i, item in enumerate(pairs_raw)]
    names = [item.name for item in pairs]
    if len(names) != len(set(names)):
        raise ValueError("pair name 不能重复")
    enabled = [item for item in pairs if item.enabled]
    devices = [(item.hand.canfd_device, item.hand.frame_id) for item in enabled]
    if len(devices) != len(set(devices)):
        raise ValueError("启用的 pair 不能重复使用相同 canfd_device/frame_id 组合")
    return RobotSystemConfig(
        pairs=pairs,
        ros_domain_id=(None if system_raw.get("ros_domain_id") is None else int(system_raw["ros_domain_id"])),
        startup_timeout=float(system_raw.get("startup_timeout", 30.0)),
        action_timeout=float(system_raw.get("action_timeout", 60.0)),
    )

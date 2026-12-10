"""Validated YAML action storage for both UR arms and O30 hands."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


ROBOT_METADATA = {
    "left": {
        "side": "left",
        "model": "ur5e",
        "ip": "172.16.0.8",
        "serial": "31255700115",
        "unit": "deg",
    },
    "right": {
        "side": "right",
        "model": "ur5e",
        "ip": "172.16.0.5",
        "serial": "31255700116",
        "unit": "deg",
    },
}

HAND_METADATA = {
    "side": "right",
    "model": "O30",
    "joint_count": 20,
    "unit": "0-255",
}


def hand_metadata(side: str) -> dict[str, Any]:
    if side not in ROBOT_METADATA:
        raise ValueError("手动作 side 必须是 left 或 right")
    return {**HAND_METADATA, "side": side}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_name(name: str) -> str:
    value = str(name).strip()
    if not value:
        raise ValueError("动作名称不能为空")
    if len(value) > 80:
        raise ValueError("动作名称不能超过 80 个字符")
    if any(ord(char) < 32 for char in value) or "/" in value or "\\" in value:
        raise ValueError("动作名称不能包含路径分隔符或控制字符")
    return value


def validate_joint_point(point: Sequence[float]) -> list[float]:
    values = [float(value) for value in point]
    if len(values) != 6:
        raise ValueError(f"关节动作点必须正好包含 6 个数，实际为 {len(values)}")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("关节动作点包含非有限数值")
    return values


def validate_points(points: Iterable[Sequence[float]]) -> list[list[float]]:
    result = [validate_joint_point(point) for point in points]
    if not result:
        raise ValueError("动作至少需要一个关节位置")
    return result


def validate_hand_point(point: Sequence[float]) -> list[float]:
    values = [float(value) for value in point]
    if len(values) != 20:
        raise ValueError(f"O30 手姿态必须正好包含 20 个数，实际为 {len(values)}")
    if not all(math.isfinite(value) and 0 <= value <= 255 for value in values):
        raise ValueError("O30 手姿态必须是 0~255 范围内的有限数值")
    return values


def validate_hand_points(points: Iterable[Sequence[float]]) -> list[list[float]]:
    result = [validate_hand_point(point) for point in points]
    if not result:
        raise ValueError("手动作至少需要一个姿态")
    return result


def validate_combined_points(points: Iterable[Sequence[float]]) -> list[list[float]]:
    result = []
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)):
            raise ValueError(f"联合动作点 {index + 1} 必须是数组")
        if len(point) == 6:
            result.append(validate_joint_point(point))
        elif len(point) == 20:
            result.append(validate_hand_point(point))
        else:
            raise ValueError(
                f"联合动作点 {index + 1} 必须是 6 维机械臂或 20 维手姿态"
            )
    if not result:
        raise ValueError("臂+手联合动作至少需要一个控制点")
    return result


class ActionLibrary:
    """Load and atomically update arm and hand action files."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, side: str) -> Path:
        if side not in {"left", "right", "dual", "left_hand", "right_hand", "left_arm_hand", "right_arm_hand"}:
            raise ValueError(f"未知动作库：{side}")
        if side.endswith("_hand"):
            return self.directory / f"{side}_actions.yaml"
        return self.directory / f"{side}_arm_actions.yaml"

    def _empty_document(self, side: str) -> dict[str, Any]:
        if side.endswith("_arm_hand"):
            arm_side = side.split("_")[0]
            return {
                "schema_version": 1,
                "robot": dict(ROBOT_METADATA[arm_side]),
                "hand": hand_metadata(arm_side),
                "actions": {},
            }
        if side in {"left_hand", "right_hand"}:
            return {
                "schema_version": 1,
                "hand": hand_metadata(side.split("_")[0]),
                "actions": {},
            }
        if side == "dual":
            return {
                "schema_version": 1,
                "robots": {
                    "left": dict(ROBOT_METADATA["left"]),
                    "right": dict(ROBOT_METADATA["right"]),
                },
                "actions": {},
            }
        return {
            "schema_version": 1,
            "robot": dict(ROBOT_METADATA[side]),
            "actions": {},
        }

    def load(self, side: str) -> dict[str, Any]:
        path = self.path_for(side)
        if not path.exists():
            return self._empty_document(side)
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"动作库根节点必须是映射：{path}")
        if int(value.get("schema_version", 0)) != 1:
            raise ValueError(f"不支持的动作库 schema_version：{path}")
        actions = value.get("actions")
        if not isinstance(actions, dict):
            raise ValueError(f"动作库 actions 必须是映射：{path}")
        if side.endswith("_arm_hand"):
            arm_side = side.split("_")[0]
            robot = value.get("robot")
            hand = value.get("hand")
            if not isinstance(robot, Mapping) or any(
                str(robot.get(key)) != str(ROBOT_METADATA[arm_side][key])
                for key in ("side", "model", "ip", "serial", "unit")
            ):
                raise ValueError(f"联合动作库的 {arm_side} 臂身份与现场配置不一致：{path}")
            if not isinstance(hand, Mapping) or any(
                str(hand.get(key)) != str(expected)
                for key, expected in hand_metadata(arm_side).items()
            ):
                raise ValueError(f"联合动作库的 {arm_side} 手身份与现场配置不一致：{path}")
        elif side in {"left_hand", "right_hand"}:
            identity = value.get("hand")
            if not isinstance(identity, Mapping) or any(
                str(identity.get(key)) != str(expected)
                for key, expected in hand_metadata(side.split("_")[0]).items()
            ):
                raise ValueError(f"{side} 动作库身份与现场配置不一致：{path}")
        elif side == "dual":
            robots = value.get("robots")
            if not isinstance(robots, Mapping):
                raise ValueError(f"双臂动作库缺少 robots 身份信息：{path}")
            for arm_side in ("left", "right"):
                identity = robots.get(arm_side)
                expected = ROBOT_METADATA[arm_side]
                if not isinstance(identity, Mapping) or any(
                    str(identity.get(key)) != str(expected[key])
                    for key in ("side", "model", "ip", "serial", "unit")
                ):
                    raise ValueError(
                        f"双臂动作库的 {arm_side} 身份与现场配置不一致：{path}"
                    )
        else:
            identity = value.get("robot")
            expected = ROBOT_METADATA[side]
            if not isinstance(identity, Mapping) or any(
                str(identity.get(key)) != str(expected[key])
                for key in ("side", "model", "ip", "serial", "unit")
            ):
                raise ValueError(f"{side} 动作库身份与现场配置不一致：{path}")
        return value

    def list_actions(self, side: str) -> list[str]:
        return sorted(self.load(side)["actions"].keys())

    def get_action(self, side: str, name: str) -> dict[str, Any]:
        value = self.load(side)["actions"].get(name)
        if not isinstance(value, dict):
            raise KeyError(f"动作不存在：{side}/{name}")
        return value

    @staticmethod
    def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        stream = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        )
        temporary = Path(stream.name)
        try:
            with stream:
                yaml.safe_dump(
                    dict(value),
                    stream,
                    allow_unicode=True,
                    sort_keys=False,
                    default_flow_style=False,
                )
                stream.flush()
                os.fsync(stream.fileno())
            # Parse the completed temporary file before replacing the library.
            checked = yaml.safe_load(temporary.read_text(encoding="utf-8"))
            if not isinstance(checked, dict):
                raise ValueError("写入后的 YAML 校验失败")
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def save_arm_action(
        self,
        side: str,
        name: str,
        points: Iterable[Sequence[float]],
        *,
        velocity_deg_s: float = 2.0,
        description: str = "",
    ) -> Path:
        if side not in {"left", "right"}:
            raise ValueError("单臂动作 side 必须是 left 或 right")
        action_name = _validate_name(name)
        normalized = validate_points(points)
        velocity = float(velocity_deg_s)
        if not math.isfinite(velocity) or velocity <= 0:
            raise ValueError("动作速度必须是正有限数")
        document = self.load(side)
        document["robot"] = dict(ROBOT_METADATA[side])
        document["actions"][action_name] = {
            "description": str(description).strip(),
            "updated_at": _timestamp(),
            "default_velocity_deg_s": velocity,
            "points": [
                {"joints": [round(value, 6) for value in point], "note": ""}
                for point in normalized
            ],
        }
        path = self.path_for(side)
        self._atomic_write(path, document)
        return path

    def save_dual_action(
        self,
        name: str,
        points: Iterable[Mapping[str, Sequence[float]]],
        *,
        velocity_deg_s: float = 2.0,
        description: str = "",
    ) -> Path:
        action_name = _validate_name(name)
        normalized = []
        for index, point in enumerate(points):
            if not isinstance(point, Mapping) or "left" not in point or "right" not in point:
                raise ValueError(f"双臂动作点 {index + 1} 必须同时包含 left 和 right")
            normalized.append(
                {
                    "left": validate_joint_point(point["left"]),
                    "right": validate_joint_point(point["right"]),
                }
            )
        if not normalized:
            raise ValueError("双臂动作至少需要一个同步关节位置")
        velocity = float(velocity_deg_s)
        if not math.isfinite(velocity) or velocity <= 0:
            raise ValueError("动作速度必须是正有限数")
        document = self.load("dual")
        document["robots"] = {
            "left": dict(ROBOT_METADATA["left"]),
            "right": dict(ROBOT_METADATA["right"]),
        }
        document["actions"][action_name] = {
            "description": str(description).strip(),
            "updated_at": _timestamp(),
            "default_velocity_deg_s": velocity,
            "points": [
                {
                    "left": [round(value, 6) for value in point["left"]],
                    "right": [round(value, 6) for value in point["right"]],
                }
                for point in normalized
            ],
        }
        path = self.path_for("dual")
        self._atomic_write(path, document)
        return path

    def save_hand_action(
        self,
        name: str,
        points: Iterable[Sequence[float]],
        *,
        side: str = "right",
        description: str = "",
    ) -> Path:
        action_name = _validate_name(name)
        normalized = validate_hand_points(points)
        identity = hand_metadata(side)
        document = self.load(f"{side}_hand")
        document["hand"] = identity
        document["actions"][action_name] = {
            "description": str(description).strip(),
            "updated_at": _timestamp(),
            "points": [
                {"positions": [int(round(value)) for value in point], "note": ""}
                for point in normalized
            ],
        }
        path = self.path_for(f"{side}_hand")
        self._atomic_write(path, document)
        return path

    def save_combined_action(
        self,
        name: str,
        points: Iterable[Sequence[float]],
        *,
        side: str = "right",
        velocity_deg_s: float = 2.0,
        description: str = "",
    ) -> Path:
        action_name = _validate_name(name)
        normalized = validate_combined_points(points)
        velocity = float(velocity_deg_s)
        if not math.isfinite(velocity) or velocity <= 0:
            raise ValueError("动作速度必须是正有限数")
        identity = hand_metadata(side)
        document = self.load(f"{side}_arm_hand")
        document["robot"] = dict(ROBOT_METADATA[side])
        document["hand"] = identity
        document["actions"][action_name] = {
            "description": str(description).strip(),
            "updated_at": _timestamp(),
            "default_velocity_deg_s": velocity,
            "points": [
                (
                    [round(value, 6) for value in point]
                    if len(point) == 6
                    else [int(round(value)) for value in point]
                )
                for point in normalized
            ],
        }
        path = self.path_for(f"{side}_arm_hand")
        self._atomic_write(path, document)
        return path

    def delete_action(self, side: str, name: str) -> Path:
        document = self.load(side)
        if name not in document["actions"]:
            raise KeyError(f"动作不存在：{side}/{name}")
        del document["actions"][name]
        path = self.path_for(side)
        self._atomic_write(path, document)
        return path

    def arm_points(self, side: str, name: str) -> list[list[float]]:
        action = self.get_action(side, name)
        raw = action.get("points")
        if not isinstance(raw, list):
            raise ValueError(f"动作 points 格式错误：{side}/{name}")
        points = []
        for value in raw:
            if not isinstance(value, Mapping) or "joints" not in value:
                raise ValueError(f"动作点格式错误：{side}/{name}")
            points.append(validate_joint_point(value["joints"]))
        return validate_points(points)

    def dual_points(self, name: str) -> list[dict[str, list[float]]]:
        action = self.get_action("dual", name)
        raw = action.get("points")
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"双臂动作 points 格式错误：{name}")
        result = []
        for value in raw:
            if not isinstance(value, Mapping):
                raise ValueError(f"双臂动作点格式错误：{name}")
            result.append(
                {
                    "left": validate_joint_point(value.get("left", [])),
                    "right": validate_joint_point(value.get("right", [])),
                }
            )
        return result

    def hand_points(self, name: str, *, side: str = "right") -> list[list[float]]:
        action = self.get_action(f"{side}_hand", name)
        raw = action.get("points")
        if not isinstance(raw, list):
            raise ValueError(f"{side} 手动作 points 格式错误：{name}")
        points = []
        for value in raw:
            if not isinstance(value, Mapping) or "positions" not in value:
                raise ValueError(f"{side} 手动作点格式错误：{name}")
            points.append(validate_hand_point(value["positions"]))
        return validate_hand_points(points)

    def combined_points(self, name: str, *, side: str = "right") -> list[list[float]]:
        action = self.get_action(f"{side}_arm_hand", name)
        raw = action.get("points")
        if not isinstance(raw, list):
            raise ValueError(f"联合动作 points 格式错误：{name}")
        return validate_combined_points(raw)

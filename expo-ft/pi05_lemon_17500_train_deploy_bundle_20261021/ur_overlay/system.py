"""机械臂与灵巧手的统一实例化和生命周期管理。"""

from __future__ import annotations

from typing import Any, Dict

from .arm.ur_adapter import UrArmAdapter
from .config import PairConfig, RobotSystemConfig
from .hand.ros_hand_client import RosHandClient


class ArmHandPair:
    def __init__(self, config: PairConfig):
        self.config = config
        self.arm = UrArmAdapter(config.arm)
        self.hand = RosHandClient(config.hand)

    def connect(self, timeout: float = 10.0) -> None:
        self.arm.connect()
        self.hand.connect()
        self.hand.wait_ready(timeout)

    def check_ready(self) -> Dict[str, Any]:
        arm_status = self.arm.status("系统就绪检查")
        hand_state = self.hand.wait_ready(timeout=float(self.config.hand.state_timeout) + 1.0)
        return {"arm": arm_status, "hand": hand_state}

    def power_on(self, timeout: float = 30.0) -> None:
        self.check_ready()
        self.arm.power_on(timeout)

    def stop(self, timeout: float = 30.0) -> None:
        # 先确认手部节点在线，再等待 UR 静止并下电。
        self.hand.wait_ready(timeout=min(timeout, 3.0))
        self.arm.power_off(timeout)

    def close(self) -> None:
        self.hand.disconnect()
        self.arm.close()

    def __enter__(self) -> "ArmHandPair":
        self.connect()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


class RobotSystem:
    def __init__(self, config: RobotSystemConfig):
        self.config = config
        self.pairs: Dict[str, ArmHandPair] = {
            item.name: ArmHandPair(item) for item in config.pairs if item.enabled
        }

    def pair(self, name: str = "right_pair") -> ArmHandPair:
        try:
            return self.pairs[name]
        except KeyError as exc:
            raise KeyError(f"未启用或不存在的控制组: {name}") from exc

    def connect(self, name: str = "right_pair", timeout: float = 10.0) -> ArmHandPair:
        pair = self.pair(name)
        pair.connect(timeout)
        return pair

    def close(self) -> None:
        for pair in self.pairs.values():
            pair.close()

    def __enter__(self) -> "RobotSystem":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

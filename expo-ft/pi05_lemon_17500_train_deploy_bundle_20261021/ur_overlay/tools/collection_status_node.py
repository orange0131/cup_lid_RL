#!/usr/bin/env python3
"""Publish normalized collection health for the UR/GELLO rosbag contract."""

from __future__ import annotations

import argparse
import time
import uuid

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from teleop_interfaces.msg import ArmCommandStatus, HandTelemetryStatus
from trajectory_msgs.msg import JointTrajectory


class CollectionStatusNode(Node):
    def __init__(self, *, session_id: str, engaged: dict[str, bool]):
        super().__init__("ur_collection_status")
        self.session_id = session_id
        self.engaged = engaged
        now = time.monotonic_ns()
        self.arm_seen = {"left": now, "right": now}
        self.hand_state_seen = {"left": 0, "right": 0}
        self.hand_command_seen = {"left": 0, "right": 0}
        self.hand_state_mono = {"left": 0, "right": 0}
        self.hand_command_mono = {"left": 0, "right": 0}
        self.sequence = 0
        self.arm_pub = self.create_publisher(ArmCommandStatus, "/teleop/arm_command_status", 10)
        self.hand_pub = self.create_publisher(HandTelemetryStatus, "/teleop/wuji/telemetry_status", 10)
        self._subscriptions = [
            self.create_subscription(JointState, "/left/joint_states", lambda _: self._arm_seen("left"), 10),
            self.create_subscription(JointState, "/right/joint_states", lambda _: self._arm_seen("right"), 10),
            self.create_subscription(JointTrajectory, "/left/scaled_joint_trajectory_controller/joint_trajectory", lambda _: self._arm_seen("left"), 10),
            self.create_subscription(JointTrajectory, "/right/scaled_joint_trajectory_controller/joint_trajectory", lambda _: self._arm_seen("right"), 10),
            self.create_subscription(JointState, "/cb_left_hand_state", lambda _: self._hand_seen("left", state=True), 10),
            self.create_subscription(JointState, "/cb_right_hand_state", lambda _: self._hand_seen("right", state=True), 10),
            self.create_subscription(JointState, "/cb_left_hand_control_cmd", lambda _: self._hand_seen("left", state=False), 10),
            self.create_subscription(JointState, "/cb_right_hand_control_cmd", lambda _: self._hand_seen("right", state=False), 10),
        ]
        self.create_timer(0.1, self._publish)

    def _arm_seen(self, side: str) -> None:
        self.arm_seen[side] = time.monotonic_ns()

    def _hand_seen(self, side: str, *, state: bool) -> None:
        value = time.monotonic_ns()
        if state:
            self.hand_state_seen[side] = value
            self.hand_state_mono[side] = value
        else:
            self.hand_command_seen[side] = value
            self.hand_command_mono[side] = value

    @staticmethod
    def _age(now: int, stamp: int) -> float:
        return float("inf") if not stamp else max(0.0, (now - stamp) / 1e9)

    def _publish(self) -> None:
        now_mono = time.monotonic_ns()
        now_ros = self.get_clock().now().to_msg()
        self.sequence += 1

        arm = ArmCommandStatus()
        arm.header.stamp = now_ros
        arm.source = "ur_ui_collection_status"
        arm.session_id = self.session_id
        arm.sequence = self.sequence
        arm.accepted_sides = []
        arm.faults = []
        for side, stamp in self.arm_seen.items():
            if self._age(now_mono, stamp) <= 0.5:
                arm.accepted_sides.append(side)
            else:
                arm.faults.append(f"{side}_state_stale")
        self.arm_pub.publish(arm)

        for side in ("left", "right"):
            state_age = self._age(now_mono, self.hand_state_seen[side])
            command_age = self._age(now_mono, self.hand_command_seen[side])
            status = HandTelemetryStatus()
            status.header.stamp = now_ros
            status.session_id = self.session_id
            status.sequence = self.sequence
            status.side = side
            status.source_wall_stamp = now_ros
            status.source_monotonic_ns = now_mono
            status.command_monotonic_ns = self.hand_command_mono[side]
            status.state_monotonic_ns = self.hand_state_mono[side]
            status.engaged = bool(self.engaged[side])
            status.command_valid = bool(self.hand_command_seen[side])
            status.state_valid = state_age <= 0.5
            status.command_freshness_sec = command_age if command_age != float("inf") else -1.0
            status.state_freshness_sec = state_age if state_age != float("inf") else -1.0
            status.state_velocity_source = "sensor_msgs/JointState"
            self.hand_pub.publish(status)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", default=uuid.uuid4().hex)
    parser.add_argument("--engaged-left", action="store_true")
    parser.add_argument("--engaged-right", action="store_true")
    args = parser.parse_args()
    rclpy.init()
    node = CollectionStatusNode(
        session_id=args.session_id,
        engaged={"left": args.engaged_left, "right": args.engaged_right},
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

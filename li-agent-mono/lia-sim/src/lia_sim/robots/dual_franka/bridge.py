"""ROS simulated device endpoints backed exclusively by native measured state."""

import math

from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from builtin_interfaces.msg import Duration
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


class DeviceBridge:
    def __init__(
        self,
        node,
        scene,
        robot_config,
        *,
        protocol,
        status_topic=None,
        encode_status=None,
        arm_velocities=False,
    ):
        self.node = node
        self.protocol = protocol
        self.encode_status = encode_status
        self.arm_velocities = arm_velocities
        self.publishers = {
            group: node.create_publisher(
                JointState, getattr(robot_config, group).state_topic, 10
            )
            for group in ("left_arm", "right_arm", "left_hand", "right_hand")
        }
        self.info = (
            node.create_publisher(String, status_topic, 10) if status_topic else None
        )
        self.commands = {
            group: node.create_publisher(
                JointTrajectory, f"/{group}_controller/joint_trajectory", 10
            )
            for group in self.protocol.hand_names
        }
        self.subscriptions = [
            node.create_subscription(
                JointState, "/joint_states", self._state, qos_profile_sensor_data
            )
        ]
        for group in ("left_hand", "right_hand"):
            self.subscriptions.append(
                node.create_subscription(
                    JointState,
                    getattr(robot_config, group).command_topic,
                    lambda message, group=group: self._command(group, message),
                    10,
                )
            )
        self.last_source_ns = 0
        self.state_count = 0

    def reset(self):
        self.last_source_ns = 0

    def _command(self, group, message):
        try:
            values = self.protocol.hand_command(group, message.name, message.position)
            self.commands[group].publish(
                JointTrajectory(
                    joint_names=list(self.protocol.hand_names[group]),
                    points=[
                        JointTrajectoryPoint(
                            positions=values,
                            time_from_start=Duration(nanosec=50_000_000),
                        )
                    ],
                )
            )
        except ValueError as error:
            self.node.get_logger().warning(f"Rejected {group} command: {error}")

    def _state(self, message):
        source = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        if source <= self.last_source_ns:
            return
        try:
            if len(message.name) != len(message.position) or len(
                set(message.name)
            ) != len(message.name):
                raise ValueError("Native feedback has malformed joint names/positions")
            positions = dict(zip(message.name, message.position, strict=True))
            if not set(self.protocol.joint_names) <= positions.keys():
                raise ValueError("Native feedback is missing independent joints")
            if not all(math.isfinite(value) for value in positions.values()):
                raise ValueError("Native feedback contains nonfinite positions")
            velocities = {}
            if self.arm_velocities and message.velocity:
                if len(message.velocity) != len(message.name) or not all(
                    math.isfinite(v) for v in message.velocity
                ):
                    raise ValueError("Native feedback has malformed joint velocities")
                velocities = dict(zip(message.name, message.velocity, strict=True))
            for group, names in (
                self.protocol.arm_names | self.protocol.hand_names
            ).items():
                state = JointState()
                state.header = message.header
                if group in self.protocol.hand_names:
                    names, values = self.protocol.hand_state(group, positions)
                    state.name, state.position = list(names), values
                else:
                    state.name = list(names)
                    state.position = [positions[name] for name in names]
                    if velocities:
                        state.velocity = [velocities[name] for name in names]
                self.publishers[group].publish(state)
            if self.info is not None:
                self.info.publish(String(data=self.encode_status(None)))
            self.last_source_ns = source
            self.state_count += 1
        except ValueError as error:
            if self.info is not None:
                self.info.publish(String(data=self.encode_status(error)))
            self.node.get_logger().error(str(error))

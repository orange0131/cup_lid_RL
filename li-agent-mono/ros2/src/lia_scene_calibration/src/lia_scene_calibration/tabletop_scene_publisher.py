from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from shape_msgs.msg import SolidPrimitive
from tf2_ros import Buffer, TransformListener


def _vector3(value: str) -> tuple[float, float, float]:
    parts = value.replace(",", " ").split()
    if len(parts) != 3:
        raise ValueError(f"expected three numbers, got {value!r}")
    return tuple(float(part) for part in parts)


def make_tabletop_collision_object(
    *,
    frame_id: str,
    object_id: str = "tabletop",
    size_xyz: str,
    center_xyz: str,
) -> CollisionObject:
    size = _vector3(size_xyz)
    if any(not math.isfinite(value) or value <= 0.0 for value in size):
        raise ValueError("tabletop size must be positive")
    center = _vector3(center_xyz)
    if not all(math.isfinite(value) for value in center):
        raise ValueError("tabletop center must be finite")
    if not frame_id or not object_id:
        raise ValueError("tabletop frame and object ID must not be empty")

    primitive = SolidPrimitive()
    primitive.type = SolidPrimitive.BOX
    primitive.dimensions = list(size)
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = center
    pose.orientation.w = 1.0

    collision = CollisionObject()
    collision.header.frame_id = frame_id
    collision.id = object_id
    collision.primitives = [primitive]
    collision.primitive_poses = [pose]
    collision.operation = CollisionObject.ADD
    return collision


class TabletopScenePublisher(Node):
    """Publish the calibrated table as persistent MoveIt scene geometry."""

    def __init__(self) -> None:
        super().__init__("lia_tabletop_scene_publisher")
        self.declare_parameter("base_frame", "")
        self.declare_parameter("tabletop_frame", "")
        self.declare_parameter("tabletop_object_id", "tabletop")
        self.declare_parameter("tabletop_size_xyz", "")
        self.declare_parameter("tabletop_center_xyz", "")
        self.declare_parameter("collision_object_topic", "/collision_object")

        if not self.get_parameter("base_frame").value:
            raise ValueError("base_frame is required for the selected scene")

        self.collision = make_tabletop_collision_object(
            frame_id=str(self.get_parameter("tabletop_frame").value),
            object_id=str(self.get_parameter("tabletop_object_id").value),
            size_xyz=str(self.get_parameter("tabletop_size_xyz").value),
            center_xyz=str(self.get_parameter("tabletop_center_xyz").value),
        )
        qos = QoSProfile(depth=1)
        qos.reliability = ReliabilityPolicy.RELIABLE
        qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.publisher = self.create_publisher(
            CollisionObject,
            str(self.get_parameter("collision_object_topic").value),
            qos,
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(0.5, self._publish_when_moveit_is_ready)

    def _publish_when_moveit_is_ready(self) -> None:
        if self.publisher.get_subscription_count() == 0:
            return
        if not self.tf_buffer.can_transform(
            str(self.get_parameter("base_frame").value),
            self.collision.header.frame_id,
            Time(),
        ):
            return
        self.collision.header.stamp = self.get_clock().now().to_msg()
        self.publisher.publish(self.collision)
        self.get_logger().info(
            f"Published tabletop collision object {self.collision.id!r} in "
            f"frame {self.collision.header.frame_id!r}"
        )
        self.timer.cancel()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TabletopScenePublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

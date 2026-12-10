from __future__ import annotations

from copy import deepcopy
import time
import math

from geometry_msgs.msg import PoseStamped
from lia_interfaces.action import EstimateObjectPose
from lia_simple_pose_estimation.frame_projection import (
    Tf2FrameTransformer,
    effective_camera_frame,
    point_for_target_frame,
)
from lia_simple_pose_estimation.mask_depth_projector import (
    MaskDepthProjector,
    ObjectCenterObservation,
)
import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from vision_msgs.msg import Detection2D, Detection3D, Detection3DArray
from vision_msgs.msg import ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray


class SimplePoseEstimator(Node):
    """EstimateObjectPose action server backed by mask/depth projection."""

    def __init__(self) -> None:
        super().__init__("lia_simple_pose_estimator")
        self.declare_parameter(
            "action_name", "/lia/cut/perception/estimate_object_pose"
        )
        self.declare_parameter("output_topic", "pose_estimation/output")
        self.declare_parameter("depth_image_topic", "/camera/depth/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("target_frame", "lemon_tabletop")
        self.declare_parameter("base_frame", "lia_root")
        self.declare_parameter("camera_frame", "")
        self.declare_parameter("tabletop_frame", "lemon_tabletop")
        self.declare_parameter("depth_unit_scale", 0.001)
        self.declare_parameter("max_sensor_time_offset_sec", 0.1)
        self.declare_parameter("depth_cache_size", 120)
        self.declare_parameter("max_observation_age_sec", 5.0)
        self.declare_parameter("tf_lookup_timeout_sec", 0.2)
        self.declare_parameter("default_timeout_sec", 2.0)
        self.declare_parameter("poll_period_sec", 0.02)
        self.declare_parameter("object_size_xyz", [0.03, 0.03, 0.03])
        self.declare_parameter("marker_topic", "/lia/cut/perception/detected_objects")

        for name in ("default_timeout_sec", "poll_period_sec", "tf_lookup_timeout_sec"):
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        _positive_size_xyz(self.get_parameter("object_size_xyz").value)
        self.callback_group = ReentrantCallbackGroup()
        self.transform_provider = Tf2FrameTransformer(
            self,
            lookup_timeout_sec=float(self.get_parameter("tf_lookup_timeout_sec").value),
        )
        self.mask_depth_projector = MaskDepthProjector(
            self,
            depth_image_topic=str(self.get_parameter("depth_image_topic").value),
            camera_info_topic=str(self.get_parameter("camera_info_topic").value),
            depth_unit_scale=float(self.get_parameter("depth_unit_scale").value),
            max_sensor_time_offset_sec=float(
                self.get_parameter("max_sensor_time_offset_sec").value
            ),
            callback_group=self.callback_group,
            depth_cache_size=int(self.get_parameter("depth_cache_size").value),
            max_observation_age_sec=float(
                self.get_parameter("max_observation_age_sec").value
            ),
        )
        self.action_server = ActionServer(
            self,
            EstimateObjectPose,
            str(self.get_parameter("action_name").value),
            self.execute_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.callback_group,
        )
        self.detection_publisher = self.create_publisher(
            Detection3DArray,
            str(self.get_parameter("output_topic").value),
            10,
        )
        marker_qos = QoSProfile(depth=1)
        marker_qos.reliability = ReliabilityPolicy.RELIABLE
        marker_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.marker_publisher = self.create_publisher(
            MarkerArray,
            str(self.get_parameter("marker_topic").value),
            marker_qos,
        )
        self.get_logger().info(
            "Simple pose estimator listening on "
            f"{self.get_parameter('action_name').value}; depth_topic="
            f"{self.get_parameter('depth_image_topic').value}, camera_info_topic="
            f"{self.get_parameter('camera_info_topic').value}, output_topic="
            f"{self.get_parameter('output_topic').value}"
        )

    async def execute_callback(self, goal_handle):
        request = goal_handle.request
        result = EstimateObjectPose.Result()
        if not math.isfinite(float(request.timeout_sec)) or request.timeout_sec < 0:
            goal_handle.abort()
            result.error_code = 42
            result.message = "timeout_sec must be finite and nonnegative"
            return result
        timeout_sec = effective_timeout(
            requested_timeout=float(request.timeout_sec),
            default_timeout=float(self.get_parameter("default_timeout_sec").value),
        )
        deadline = time.monotonic() + timeout_sec
        poll_period = max(float(self.get_parameter("poll_period_sec").value), 0.005)

        goal_handle.publish_feedback(
            EstimateObjectPose.Feedback(progress=0.1, state="waiting_for_rgbd")
        )
        while time.monotonic() <= deadline:
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                result.success = False
                result.error_code = 90
                result.message = "simple pose estimation canceled"
                return result
            if self._rgbd_ready():
                break
            time.sleep(poll_period)
        else:
            goal_handle.abort()
            result.success = False
            result.error_code = 40
            result.message = (
                "timed out waiting for depth image and CameraInfo on "
                f"{self.get_parameter('depth_image_topic').value}, "
                f"{self.get_parameter('camera_info_topic').value}"
            )
            return result

        try:
            observation = self.mask_depth_projector.estimate_center(
                mask_msg=request.segmentation_mask,
                transform_provider=self.transform_provider,
                camera_frame=str(self.get_parameter("camera_frame").value),
                tabletop_frame=str(self.get_parameter("tabletop_frame").value),
            )
            pose = make_pose_from_observation(
                clock=self.get_clock(),
                observation=observation,
                target_frame=(
                    str(request.target_frame)
                    or str(self.get_parameter("target_frame").value)
                ),
                configured_camera_frame=str(self.get_parameter("camera_frame").value),
                base_frame=str(self.get_parameter("base_frame").value),
                tabletop_frame=str(self.get_parameter("tabletop_frame").value),
                transform_provider=self.transform_provider,
            )
            result.detections = make_detection_array(
                pose=pose,
                source_detection=request.detection,
                size_xyz=_positive_size_xyz(
                    self.get_parameter("object_size_xyz").value
                ),
            )
        except Exception as exc:
            goal_handle.abort()
            result.success = False
            result.error_code = 41
            result.message = f"simple pose estimation failed: {exc}"
            return result

        goal_handle.publish_feedback(
            EstimateObjectPose.Feedback(progress=1.0, state="pose_estimated")
        )
        result.success = True
        result.error_code = 0
        result.message = (
            "simple mask/depth pose estimated "
            f"from {observation.valid_depth_points} valid depth points"
        )
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
            result.success = False
            result.error_code = 90
            result.message = "simple pose estimation canceled"
            return result
        self.detection_publisher.publish(result.detections)
        self.marker_publisher.publish(markers_from_detection_array(result.detections))
        result.valid_depth_points = int(observation.valid_depth_points)
        result.mask_pixels = int(observation.mask_pixels)
        goal_handle.succeed()
        return result

    def cancel_callback(self, goal_handle) -> CancelResponse:
        self.get_logger().info("Cancel requested for EstimateObjectPose goal")
        return CancelResponse.ACCEPT

    def destroy_node(self) -> bool:
        self.action_server.destroy()
        self.mask_depth_projector.destroy(self)
        self.transform_provider.close()
        return super().destroy_node()

    def _rgbd_ready(self) -> bool:
        return (
            self.mask_depth_projector.latest_depth_msg is not None
            and self.mask_depth_projector.latest_camera_info is not None
        )


def make_pose_from_observation(
    *,
    clock,
    observation: ObjectCenterObservation,
    target_frame: str,
    configured_camera_frame: str,
    base_frame: str,
    tabletop_frame: str,
    transform_provider,
) -> PoseStamped:
    camera_frame = effective_camera_frame(
        configured_camera_frame=configured_camera_frame,
        observed_camera_frame=observation.camera_frame,
    )
    frame, point = point_for_target_frame(
        target_frame=target_frame,
        center_camera=observation.center_camera,
        center_tabletop=observation.center_tabletop,
        camera_frame=camera_frame,
        base_frame=base_frame,
        tabletop_frame=tabletop_frame,
        transform_provider=transform_provider,
        stamp=observation.stamp,
    )
    pose = PoseStamped()
    pose.header.stamp = observation.stamp
    pose.header.frame_id = frame
    pose.pose.position.x = float(point[0])
    pose.pose.position.y = float(point[1])
    pose.pose.position.z = float(point[2])
    pose.pose.orientation.w = 1.0
    return pose


def make_detection_array(
    *,
    pose: PoseStamped,
    source_detection: Detection2D,
    size_xyz: tuple[float, float, float],
) -> Detection3DArray:
    """Wrap one simple center estimate in the standard 3D detection contract."""
    detection = Detection3D()
    detection.header = pose.header
    detection.id = source_detection.id
    detection.bbox.center = pose.pose
    detection.bbox.size.x = size_xyz[0]
    detection.bbox.size.y = size_xyz[1]
    detection.bbox.size.z = size_xyz[2]

    source_results = list(source_detection.results)
    if not source_results:
        source_results = [None]
    for source_result in source_results:
        result = ObjectHypothesisWithPose()
        if source_result is None:
            result.hypothesis.class_id = source_detection.id
            result.hypothesis.score = 1.0
        else:
            result.hypothesis = source_result.hypothesis
        result.pose.pose = pose.pose
        detection.results.append(result)

    detections = Detection3DArray()
    detections.header = pose.header
    detections.detections.append(detection)
    return detections


def _positive_size_xyz(values) -> tuple[float, float, float]:
    if len(values) != 3:
        raise RuntimeError("object_size_xyz must contain exactly three values")
    size = tuple(float(value) for value in values)
    if any(not math.isfinite(value) or value <= 0.0 for value in size):
        raise RuntimeError("object_size_xyz values must be positive")
    return size


def markers_from_detection_array(detections: Detection3DArray) -> MarkerArray:
    """Render the latest detections without changing the MoveIt collision world."""
    markers = MarkerArray()
    clear = Marker()
    clear.action = Marker.DELETEALL
    markers.markers.append(clear)

    for index, detection in enumerate(detections.detections):
        header = detection.header
        if not header.frame_id:
            header = detections.header
        label = detection.id or "detected_object"
        if detection.results and detection.results[0].hypothesis.class_id:
            label = detection.results[0].hypothesis.class_id

        shape = Marker()
        shape.header = header
        shape.ns = "detected_objects"
        shape.id = index * 2
        shape.type = Marker.SPHERE
        shape.action = Marker.ADD
        shape.pose = deepcopy(detection.bbox.center)
        shape.scale.x = float(detection.bbox.size.x)
        shape.scale.y = float(detection.bbox.size.y)
        shape.scale.z = float(detection.bbox.size.z)
        shape.color.r = 1.0
        shape.color.g = 0.8
        shape.color.b = 0.1
        shape.color.a = 0.85
        markers.markers.append(shape)

        text_marker = Marker()
        text_marker.header = header
        text_marker.ns = "detected_object_labels"
        text_marker.id = index * 2 + 1
        text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.action = Marker.ADD
        text_marker.pose = deepcopy(detection.bbox.center)
        text_marker.pose.position.z += float(detection.bbox.size.z) * 0.5 + 0.03
        text_marker.pose.orientation.w = 1.0
        text_marker.scale.z = 0.035
        text_marker.color.r = 1.0
        text_marker.color.g = 1.0
        text_marker.color.b = 1.0
        text_marker.color.a = 1.0
        text_marker.text = label
        markers.markers.append(text_marker)
    return markers


def effective_timeout(*, requested_timeout: float, default_timeout: float) -> float:
    if not math.isfinite(requested_timeout) or requested_timeout < 0:
        raise ValueError("requested timeout must be finite and nonnegative")
    if not math.isfinite(default_timeout) or default_timeout <= 0:
        raise ValueError("default timeout must be finite and positive")
    if requested_timeout > 0.0:
        return requested_timeout
    return max(default_timeout, 0.001)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SimplePoseEstimator()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()

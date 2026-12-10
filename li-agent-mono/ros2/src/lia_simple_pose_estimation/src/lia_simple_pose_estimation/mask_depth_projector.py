"""mask-depth projection utilities for converting segmentation masks into 3D centers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from threading import Lock

from builtin_interfaces.msg import Time

from cv_bridge import CvBridge
import numpy as np
from rclpy.callback_groups import CallbackGroup
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from rclpy.qos import qos_profile_sensor_data

from lia_simple_pose_estimation.frame_projection import (
    FrameTransformer,
    center_camera_to_tabletop,
)


MIN_DEPTH_M = 0.02
MAX_DEPTH_M = 5.0


@dataclass(frozen=True)
class ObjectCenterObservation:
    """Robust object center estimated from the latest depth image and SAM3 mask."""

    center_camera: np.ndarray
    center_tabletop: np.ndarray
    camera_frame: str
    valid_depth_points: int
    mask_pixels: int
    stamp: Time = field(default_factory=Time)


class MaskDepthProjector:
    """Subscribes to depth/intrinsics and estimates centers from masks."""

    def __init__(
        self,
        node: Node,
        *,
        depth_image_topic: str,
        camera_info_topic: str,
        depth_unit_scale: float,
        max_sensor_time_offset_sec: float,
        mask_image_topic: str | None = None,
        callback_group: CallbackGroup | None = None,
        depth_cache_size: int = 120,
        max_observation_age_sec: float = 5.0,
    ) -> None:
        if depth_cache_size < 1:
            raise ValueError("depth_cache_size must be positive")
        if not math.isfinite(depth_unit_scale) or depth_unit_scale <= 0:
            raise ValueError("depth_unit_scale must be finite and positive")
        if (
            not math.isfinite(max_sensor_time_offset_sec)
            or max_sensor_time_offset_sec <= 0
        ):
            raise ValueError("max_sensor_time_offset_sec must be finite and positive")
        if not math.isfinite(max_observation_age_sec) or max_observation_age_sec <= 0:
            raise ValueError("max_observation_age_sec must be finite and positive")
        self.bridge = CvBridge()
        self._clock = node.get_clock()
        self._lock = Lock()
        # ponytail: bounded image history; tune the size for camera rate/inference latency.
        self._depth_frames = deque(maxlen=depth_cache_size)
        self._camera_infos = deque(maxlen=depth_cache_size)
        self.max_observation_age_sec = max_observation_age_sec
        self.depth_unit_scale = depth_unit_scale
        self.max_sensor_time_offset_sec = max_sensor_time_offset_sec
        self.latest_depth_msg: Image | None = None
        self.latest_camera_info: CameraInfo | None = None
        self.latest_mask_msg: Image | None = None
        self.depth_sub = node.create_subscription(
            Image,
            depth_image_topic,
            self._on_depth_image,
            qos_profile_sensor_data,
            callback_group=callback_group,
        )
        self.camera_info_sub = node.create_subscription(
            CameraInfo,
            camera_info_topic,
            self._on_camera_info,
            qos_profile_sensor_data,
            callback_group=callback_group,
        )
        self.mask_sub = None
        if mask_image_topic:
            self.mask_sub = node.create_subscription(
                Image,
                mask_image_topic,
                self.observe_mask,
                1,
                callback_group=callback_group,
            )

    def estimate_latest_center(
        self,
        *,
        transform_provider: FrameTransformer | None = None,
        camera_frame: str = "",
        tabletop_frame: str = "lemon_tabletop",
    ) -> ObjectCenterObservation:
        """Estimate object center from the latest subscribed mask."""
        if self.latest_mask_msg is None:
            raise RuntimeError("no segmentation mask received yet")
        return self.estimate_center(
            mask_msg=self.latest_mask_msg,
            transform_provider=transform_provider,
            camera_frame=camera_frame,
            tabletop_frame=tabletop_frame,
        )

    def estimate_center(
        self,
        *,
        mask_msg: Image,
        transform_provider: FrameTransformer | None = None,
        camera_frame: str = "",
        tabletop_frame: str = "lemon_tabletop",
    ) -> ObjectCenterObservation:
        """Estimate object center in camera and tabletop frames."""
        validate_mask_image(mask_msg)
        if _stamp_is_zero(mask_msg.header.stamp):
            raise RuntimeError("segmentation mask must carry its capture timestamp")
        age = self._clock.now().nanoseconds * 1e-9 - _stamp_to_sec(
            mask_msg.header.stamp
        )
        if age > self.max_observation_age_sec or age < -self.max_sensor_time_offset_sec:
            raise RuntimeError(
                "segmentation observation is stale or from a future clock"
            )
        with self._lock:
            if not self._depth_frames:
                raise RuntimeError("no depth image received yet")
            if not self._camera_infos:
                raise RuntimeError("no camera info received yet")
            depth_msg = min(
                self._depth_frames,
                key=lambda msg: abs(
                    _stamp_to_sec(msg.header.stamp)
                    - _stamp_to_sec(mask_msg.header.stamp)
                ),
            )
            camera_info = min(
                self._camera_infos,
                key=lambda msg: abs(
                    _stamp_to_sec(msg.header.stamp)
                    - _stamp_to_sec(mask_msg.header.stamp)
                ),
            )
        validate_sensor_alignment(
            mask_msg=mask_msg,
            depth_msg=depth_msg,
            camera_info=camera_info,
            max_time_offset_sec=self.max_sensor_time_offset_sec,
        )

        mask = image_mask_to_bool(
            self.bridge.imgmsg_to_cv2(mask_msg, desired_encoding="mono8")
        )
        depth_m = image_depth_to_meters(
            self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough"),
            depth_unit_scale=self.depth_unit_scale,
            encoding=depth_msg.encoding,
        )
        if (camera_info.height, camera_info.width) != depth_m.shape:
            raise RuntimeError(
                "CameraInfo dimensions must match the registered depth image"
            )
        intrinsics = camera_info_to_intrinsics(camera_info)
        points_camera = masked_depth_to_points_camera(depth_m, mask, intrinsics)
        if points_camera.size == 0:
            raise RuntimeError("segmentation mask has no valid depth points")
        center_camera = robust_center(points_camera)
        observed_camera_frame = camera_info.header.frame_id
        if camera_frame and camera_frame != observed_camera_frame:
            raise RuntimeError("camera_frame must match the CameraInfo optical frame")
        active_camera_frame = observed_camera_frame
        if not active_camera_frame:
            raise RuntimeError(
                "CameraInfo has no frame_id and camera_frame parameter is empty"
            )
        center_tabletop = center_camera_to_tabletop(
            center_camera=center_camera,
            camera_frame=active_camera_frame,
            tabletop_frame=tabletop_frame,
            transform_provider=transform_provider,
            stamp=mask_msg.header.stamp,
        )
        return ObjectCenterObservation(
            center_camera=center_camera,
            center_tabletop=center_tabletop,
            camera_frame=observed_camera_frame,
            valid_depth_points=int(points_camera.shape[0]),
            mask_pixels=int(mask.sum()),
            stamp=mask_msg.header.stamp,
        )

    def destroy(self, node: Node) -> None:
        node.destroy_subscription(self.depth_sub)
        node.destroy_subscription(self.camera_info_sub)
        if self.mask_sub is not None:
            node.destroy_subscription(self.mask_sub)

    def _on_depth_image(self, msg: Image) -> None:
        with self._lock:
            self.latest_depth_msg = msg
            self._depth_frames.append(msg)

    def _on_camera_info(self, msg: CameraInfo) -> None:
        with self._lock:
            self.latest_camera_info = msg
            self._camera_infos.append(msg)

    def observe_mask(self, msg: Image) -> None:
        self.latest_mask_msg = msg


def camera_info_to_intrinsics(
    camera_info: CameraInfo,
) -> tuple[float, float, float, float]:
    """Extract fx, fy, cx, cy from a CameraInfo K matrix."""
    values = (
        float(camera_info.k[0]),
        float(camera_info.k[4]),
        float(camera_info.k[2]),
        float(camera_info.k[5]),
    )
    if (
        not all(math.isfinite(value) for value in values)
        or values[0] <= 0
        or values[1] <= 0
    ):
        raise RuntimeError("CameraInfo requires finite intrinsics with positive fx/fy")
    return values


def image_mask_to_bool(mask_image: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask_image)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(bool)


def image_depth_to_meters(
    depth_image: np.ndarray, *, depth_unit_scale: float, encoding: str | None = None
) -> np.ndarray:
    depth = np.asarray(depth_image)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    if encoding not in (None, "16UC1", "32FC1"):
        raise RuntimeError(f"unsupported depth encoding: {encoding!r}")
    scale = (
        1.0
        if encoding == "32FC1" or (encoding is None and depth.dtype.kind == "f")
        else depth_unit_scale
    )
    return depth.astype(np.float32) * float(scale)


def validate_mask_image(mask_msg: Image) -> None:
    """Reject empty action goals before cv_bridge emits a low-level encoding error."""
    if mask_msg.height == 0 or mask_msg.width == 0 or not mask_msg.encoding:
        raise RuntimeError(
            "segmentation mask image is empty; send a mask returned by "
            "SegmentByText instead of a bare EstimateObjectPose goal"
        )
    if not mask_msg.data:
        raise RuntimeError("segmentation mask image has no pixel data")


def masked_depth_to_points_camera(
    depth_m: np.ndarray,
    mask: np.ndarray,
    intrinsics: tuple[float, float, float, float],
) -> np.ndarray:
    if mask.shape != depth_m.shape:
        raise RuntimeError(f"mask shape {mask.shape} != depth shape {depth_m.shape}")
    fx, fy, cx, cy = intrinsics
    if not all(math.isfinite(value) for value in intrinsics) or fx <= 0 or fy <= 0:
        raise RuntimeError("invalid camera intrinsics")
    valid = (
        mask & np.isfinite(depth_m) & (depth_m > MIN_DEPTH_M) & (depth_m < MAX_DEPTH_M)
    )
    v_coords, u_coords = np.nonzero(valid)
    if len(u_coords) == 0:
        return np.empty((0, 3), dtype=np.float32)
    z = depth_m[valid]
    x = (u_coords.astype(np.float32) - cx) * z / fx
    y = (v_coords.astype(np.float32) - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def robust_center(points: np.ndarray, *, radius_m: float = 0.05) -> np.ndarray:
    """Reject depth edge outliers and average the remaining object points."""
    median = np.median(points, axis=0)
    inliers = points[np.linalg.norm(points - median, axis=1) < radius_m]
    if len(inliers) == 0:
        return points.mean(axis=0)
    return inliers.mean(axis=0)


def validate_sensor_alignment(
    *,
    mask_msg: Image,
    depth_msg: Image,
    camera_info: CameraInfo,
    max_time_offset_sec: float,
) -> None:
    """Reject clearly inconsistent mask/depth/CameraInfo inputs."""
    if (
        mask_msg.header.frame_id
        and camera_info.header.frame_id
        and mask_msg.header.frame_id != camera_info.header.frame_id
    ):
        raise RuntimeError(
            "segmentation mask frame "
            f"{mask_msg.header.frame_id!r} != CameraInfo frame "
            f"{camera_info.header.frame_id!r}"
        )
    if (
        depth_msg.header.frame_id
        and camera_info.header.frame_id
        and depth_msg.header.frame_id != camera_info.header.frame_id
    ):
        raise RuntimeError(
            f"depth frame {depth_msg.header.frame_id!r} != CameraInfo frame "
            f"{camera_info.header.frame_id!r}; RGBD pose estimation expects "
            "registered depth in the camera info frame"
        )
    if not all(msg.header.frame_id for msg in (mask_msg, depth_msg, camera_info)):
        raise RuntimeError(
            "mask, depth, and CameraInfo require nonempty optical frame IDs"
        )
    if not math.isfinite(max_time_offset_sec) or max_time_offset_sec <= 0:
        raise RuntimeError("timestamp tolerance must be finite and positive")
    if _stamp_is_zero(mask_msg.header.stamp) or _stamp_is_zero(depth_msg.header.stamp):
        raise RuntimeError("mask and depth require nonzero capture timestamps")
    delta_sec = abs(
        _stamp_to_sec(mask_msg.header.stamp) - _stamp_to_sec(depth_msg.header.stamp)
    )
    if delta_sec > max_time_offset_sec:
        raise RuntimeError(
            "segmentation mask and depth image timestamps differ by "
            f"{delta_sec:.3f}s, exceeding {max_time_offset_sec:.3f}s"
        )


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _stamp_is_zero(stamp) -> bool:
    return int(stamp.sec) == 0 and int(stamp.nanosec) == 0

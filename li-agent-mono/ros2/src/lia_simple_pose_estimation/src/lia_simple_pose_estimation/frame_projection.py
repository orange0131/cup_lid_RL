from __future__ import annotations

from typing import Protocol

import numpy as np
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener


class FrameTransformer(Protocol):
    """Transforms points between named ROS frames."""

    def transform_point(
        self,
        point: np.ndarray,
        *,
        source_frame: str,
        target_frame: str,
        stamp=None,
    ) -> np.ndarray:
        """Return point expressed in target_frame."""


class Tf2FrameTransformer:
    """Frame transformer backed by the active ROS TF graph."""

    def __init__(self, node, *, lookup_timeout_sec: float = 0.2) -> None:
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, node)
        self.lookup_timeout_sec = lookup_timeout_sec
        self._jump_handle = node.get_clock().create_jump_callback(
            JumpThreshold(
                min_forward=None,
                min_backward=Duration(nanoseconds=-1),
                on_clock_change=True,
            ),
            post_callback=self._on_clock_jump,
        )

    def _on_clock_jump(self, jump) -> None:
        # Dynamic history cannot span clock epochs; tf2 keeps static calibration.
        self.buffer.clear()

    def close(self) -> None:
        self._jump_handle.unregister()
        self.listener.unregister()

    def transform_point(
        self,
        point: np.ndarray,
        *,
        source_frame: str,
        target_frame: str,
        stamp=None,
    ) -> np.ndarray:
        if source_frame == target_frame:
            return np.asarray(point, dtype=float)
        try:
            transform = self.buffer.lookup_transform(
                target_frame,
                source_frame,
                Time.from_msg(stamp) if stamp is not None else Time(),
                timeout=Duration(seconds=self.lookup_timeout_sec),
            )
        except TransformException as exc:
            raise RuntimeError(
                f"TF transform {source_frame!r} -> {target_frame!r} is unavailable"
            ) from exc
        return apply_transform(transform, point)


def point_for_target_frame(
    *,
    target_frame: str,
    center_camera,
    center_tabletop,
    camera_frame: str,
    base_frame: str,
    tabletop_frame: str,
    transform_provider: FrameTransformer | None = None,
    stamp=None,
):
    """Return the object center in a supported target frame.

    Unknown target frames are rejected. Returning tabletop coordinates while
    labeling them as an arbitrary frame would break downstream motion planning.
    """
    frame = target_frame or tabletop_frame
    if frame == camera_frame:
        return frame, center_camera
    if frame == base_frame:
        if transform_provider is not None:
            return frame, transform_provider.transform_point(
                center_tabletop,
                source_frame=tabletop_frame,
                target_frame=base_frame,
                stamp=stamp,
            )
        raise RuntimeError(
            f"TF transform {tabletop_frame!r} -> {base_frame!r} is required"
        )
    if frame == tabletop_frame:
        return frame, center_tabletop
    raise RuntimeError(
        f"unsupported target_frame {frame!r}; expected one of "
        f"{tabletop_frame!r}, {base_frame!r}, or {camera_frame!r}"
    )


def center_camera_to_tabletop(
    *,
    center_camera,
    camera_frame: str,
    tabletop_frame: str,
    transform_provider: FrameTransformer | None = None,
    stamp=None,
):
    if transform_provider is not None:
        return transform_provider.transform_point(
            center_camera,
            source_frame=camera_frame,
            target_frame=tabletop_frame,
            stamp=stamp,
        )
    raise RuntimeError(
        f"TF transform {camera_frame!r} -> {tabletop_frame!r} is required"
    )


def effective_camera_frame(
    *, configured_camera_frame: str, observed_camera_frame: str
) -> str:
    if (
        configured_camera_frame
        and observed_camera_frame
        and configured_camera_frame != observed_camera_frame
    ):
        raise RuntimeError("camera_frame must match the CameraInfo optical frame")
    frame = configured_camera_frame or observed_camera_frame
    if not frame:
        raise RuntimeError(
            "CameraInfo has no frame_id and camera_frame parameter is empty"
        )
    return frame


def apply_transform(transform, point: np.ndarray) -> np.ndarray:
    translation = np.array(
        [
            transform.transform.translation.x,
            transform.transform.translation.y,
            transform.transform.translation.z,
        ],
        dtype=float,
    )
    quaternion_xyzw = np.array(
        [
            transform.transform.rotation.x,
            transform.transform.rotation.y,
            transform.transform.rotation.z,
            transform.transform.rotation.w,
        ],
        dtype=float,
    )
    rotation = quaternion_xyzw_to_matrix(quaternion_xyzw)
    return rotation @ np.asarray(point, dtype=float) + translation


def quaternion_xyzw_to_matrix(quaternion_xyzw: np.ndarray | list[float]) -> np.ndarray:
    """Convert a quaternion in ROS xyzw order to a 3x3 rotation matrix."""
    x, y, z, w = np.asarray(quaternion_xyzw, dtype=float)
    norm = float(np.sqrt(x * x + y * y + z * z + w * w))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("zero-norm quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )

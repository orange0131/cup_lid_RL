import numpy as np
import pytest
from sensor_msgs.msg import CameraInfo, Image

from lia_simple_pose_estimation.frame_projection import (
    center_camera_to_tabletop,
    effective_camera_frame,
    point_for_target_frame,
)
from lia_simple_pose_estimation.mask_depth_projector import (
    ObjectCenterObservation,
    camera_info_to_intrinsics,
    image_depth_to_meters,
    image_mask_to_bool,
    masked_depth_to_points_camera,
    robust_center,
    validate_mask_image,
    validate_sensor_alignment,
)


class RecordingTransformProvider:
    def __init__(self):
        self.calls = []

    def transform_point(
        self, point, *, source_frame: str, target_frame: str, stamp=None
    ):
        self.calls.append((source_frame, target_frame, np.asarray(point, dtype=float)))
        if (
            source_frame == "camera_color_optical_frame"
            and target_frame == "lemon_tabletop"
        ):
            return np.asarray(point, dtype=float) + np.array([0.1, 0.2, -0.3])
        if source_frame == "lemon_tabletop" and target_frame == "lia_root":
            return np.asarray(point, dtype=float) + np.array([1.0, 2.0, 3.0])
        raise RuntimeError(f"unexpected transform {source_frame} -> {target_frame}")


def test_masked_depth_to_points_camera_projects_valid_mask_pixels():
    mask = image_mask_to_bool(np.array([[0, 255], [0, 255]], dtype=np.uint8))
    depth_m = image_depth_to_meters(
        np.array([[1000, 1000], [1000, 0]], dtype=np.uint16),
        depth_unit_scale=0.001,
    )

    points = masked_depth_to_points_camera(
        depth_m,
        mask,
        intrinsics=(100.0, 100.0, 0.0, 0.0),
    )

    assert points.shape == (1, 3)
    np.testing.assert_allclose(points[0], [0.01, 0.0, 1.0])


def test_masked_depth_rejects_shape_mismatch():
    with pytest.raises(RuntimeError, match="mask shape"):
        masked_depth_to_points_camera(
            np.ones((2, 2), dtype=np.float32),
            np.ones((3, 3), dtype=bool),
            intrinsics=(1.0, 1.0, 0.0, 0.0),
        )


def test_validate_mask_image_rejects_empty_action_goal_mask():
    with pytest.raises(RuntimeError, match="bare EstimateObjectPose goal"):
        validate_mask_image(Image())


def test_robust_center_rejects_far_depth_outlier():
    points = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.01, 0.0, 1.0],
            [10.0, 10.0, 10.0],
        ],
        dtype=np.float32,
    )

    np.testing.assert_allclose(
        robust_center(points, radius_m=0.05),
        [0.005, 0.0, 1.0],
        atol=1e-6,
    )


def test_camera_info_intrinsics_from_k_matrix():
    camera_info = CameraInfo()
    camera_info.k = [100.0, 0.0, 10.0, 0.0, 101.0, 11.0, 0.0, 0.0, 1.0]

    assert camera_info_to_intrinsics(camera_info) == (100.0, 101.0, 10.0, 11.0)


def test_point_for_target_frame_defaults_to_tabletop_frame():
    center_camera = np.array([0.1, 0.2, 0.3])
    center_tabletop = np.array([0.42, 0.0, -0.4])

    frame, point = point_for_target_frame(
        target_frame="",
        center_camera=center_camera,
        center_tabletop=center_tabletop,
        camera_frame="camera_color_optical_frame",
        base_frame="lia_root",
        tabletop_frame="lemon_tabletop",
    )

    assert frame == "lemon_tabletop"
    np.testing.assert_allclose(point, center_tabletop)


def test_point_for_target_frame_requires_tf_for_base_frame():
    center_camera = np.array([0.1, 0.2, 0.3])
    center_tabletop = np.array([0.42, 0.0, -0.4])

    with pytest.raises(RuntimeError, match="TF transform"):
        point_for_target_frame(
            target_frame="lia_root",
            center_camera=center_camera,
            center_tabletop=center_tabletop,
            camera_frame="camera_color_optical_frame",
            base_frame="lia_root",
            tabletop_frame="lemon_tabletop",
        )


def test_center_camera_to_tabletop_uses_runtime_tf_provider_when_available():
    provider = RecordingTransformProvider()
    center_camera = np.array([0.1, 0.2, 0.3])

    center_tabletop = center_camera_to_tabletop(
        center_camera=center_camera,
        camera_frame="camera_color_optical_frame",
        tabletop_frame="lemon_tabletop",
        transform_provider=provider,
    )

    assert provider.calls[0][0:2] == ("camera_color_optical_frame", "lemon_tabletop")
    np.testing.assert_allclose(center_tabletop, [0.2, 0.4, 0.0])


def test_point_for_target_frame_uses_runtime_tf_provider_for_base_output():
    provider = RecordingTransformProvider()
    center_tabletop = np.array([0.42, 0.0, -0.4])

    frame, point = point_for_target_frame(
        target_frame="lia_root",
        center_camera=np.array([0.1, 0.2, 0.3]),
        center_tabletop=center_tabletop,
        camera_frame="camera_color_optical_frame",
        base_frame="lia_root",
        tabletop_frame="lemon_tabletop",
        transform_provider=provider,
    )

    assert frame == "lia_root"
    assert provider.calls[0][0:2] == ("lemon_tabletop", "lia_root")
    np.testing.assert_allclose(point, center_tabletop + np.array([1.0, 2.0, 3.0]))


def test_point_for_target_frame_rejects_unknown_frame():
    with pytest.raises(RuntimeError, match="unsupported target_frame"):
        point_for_target_frame(
            target_frame="map",
            center_camera=np.array([0.1, 0.2, 0.3]),
            center_tabletop=np.array([0.42, 0.0, -0.4]),
            camera_frame="camera_color_optical_frame",
            base_frame="lia_root",
            tabletop_frame="lemon_tabletop",
        )


def test_effective_camera_frame_rejects_relabeling_coordinates():
    with pytest.raises(RuntimeError, match="must match"):
        effective_camera_frame(
            configured_camera_frame="wrong", observed_camera_frame="optical"
        )


def test_effective_camera_frame_uses_camera_info_frame_when_unconfigured():
    assert (
        effective_camera_frame(
            configured_camera_frame="",
            observed_camera_frame="camera_info_frame",
        )
        == "camera_info_frame"
    )


def test_effective_camera_frame_rejects_missing_frame():
    with pytest.raises(RuntimeError, match="CameraInfo has no frame_id"):
        effective_camera_frame(configured_camera_frame="", observed_camera_frame="")


def test_sensor_alignment_rejects_mask_camera_frame_mismatch():
    mask_msg = _image(frame_id="color_optical_frame", sec=1)
    depth_msg = _image(frame_id="depth_optical_frame", sec=1)
    camera_info = _camera_info(frame_id="camera_color_optical_frame", sec=1)

    with pytest.raises(RuntimeError, match="segmentation mask frame"):
        validate_sensor_alignment(
            mask_msg=mask_msg,
            depth_msg=depth_msg,
            camera_info=camera_info,
            max_time_offset_sec=0.2,
        )


def test_sensor_alignment_rejects_depth_camera_frame_mismatch():
    mask_msg = _image(frame_id="camera_color_optical_frame", sec=1)
    depth_msg = _image(frame_id="camera_depth_optical_frame", sec=1)
    camera_info = _camera_info(frame_id="camera_color_optical_frame", sec=1)

    with pytest.raises(RuntimeError, match="registered depth"):
        validate_sensor_alignment(
            mask_msg=mask_msg,
            depth_msg=depth_msg,
            camera_info=camera_info,
            max_time_offset_sec=0.2,
        )


def test_sensor_alignment_rejects_stale_depth():
    mask_msg = _image(frame_id="camera_color_optical_frame", sec=10, nanosec=0)
    depth_msg = _image(frame_id="camera_color_optical_frame", sec=10, nanosec=500000000)
    camera_info = _camera_info(frame_id="camera_color_optical_frame", sec=10)

    with pytest.raises(RuntimeError, match="timestamps differ"):
        validate_sensor_alignment(
            mask_msg=mask_msg,
            depth_msg=depth_msg,
            camera_info=camera_info,
            max_time_offset_sec=0.2,
        )


def test_sensor_alignment_allows_stale_depth_when_static_scene_window_is_configured():
    validate_sensor_alignment(
        mask_msg=_image(frame_id="camera_color_optical_frame", sec=10, nanosec=0),
        depth_msg=_image(frame_id="camera_color_optical_frame", sec=17, nanosec=0),
        camera_info=_camera_info(frame_id="camera_color_optical_frame", sec=17),
        max_time_offset_sec=10.0,
    )


def test_sensor_alignment_rejects_zero_timestamps():
    with pytest.raises(RuntimeError, match="nonzero capture timestamps"):
        validate_sensor_alignment(
            mask_msg=_image(frame_id="camera_color_optical_frame", sec=0),
            depth_msg=_image(frame_id="camera_color_optical_frame", sec=0),
            camera_info=_camera_info(frame_id="camera_color_optical_frame", sec=0),
            max_time_offset_sec=0.2,
        )


def test_object_center_observation_carries_processor_outputs():
    observation = ObjectCenterObservation(
        center_camera=np.array([0.1, 0.2, 0.3]),
        center_tabletop=np.array([0.4, 0.0, -0.2]),
        camera_frame="camera_color_optical_frame",
        valid_depth_points=12,
        mask_pixels=20,
    )

    assert observation.camera_frame == "camera_color_optical_frame"
    assert observation.valid_depth_points == 12
    assert observation.mask_pixels == 20


def _image(*, frame_id: str, sec: int, nanosec: int = 0) -> Image:
    msg = Image()
    msg.header.frame_id = frame_id
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nanosec
    return msg


def _camera_info(*, frame_id: str, sec: int, nanosec: int = 0) -> CameraInfo:
    msg = CameraInfo()
    msg.header.frame_id = frame_id
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nanosec
    return msg


def test_float_depth_is_already_meters_and_invalid_intrinsics_fail():
    np.testing.assert_allclose(
        image_depth_to_meters(
            np.array([[1.25]], dtype=np.float32), depth_unit_scale=0.001
        ),
        [[1.25]],
    )
    with pytest.raises(RuntimeError, match="intrinsics"):
        camera_info_to_intrinsics(CameraInfo())


def test_delayed_mask_uses_matching_depth_and_preserves_capture_time():
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from cv_bridge import CvBridge
    from lia_simple_pose_estimation.mask_depth_projector import MaskDepthProjector

    rclpy.init()
    node = Node("test_depth_pairing")
    projector = MaskDepthProjector(
        node,
        depth_image_topic="depth",
        camera_info_topic="info",
        depth_unit_scale=0.001,
        max_sensor_time_offset_sec=0.05,
    )
    bridge = CvBridge()
    stamp = Time(nanoseconds=node.get_clock().now().nanoseconds - 1000000000).to_msg()
    mask = bridge.cv2_to_imgmsg(np.full((2, 2), 255, dtype=np.uint8), encoding="mono8")
    mask.header.stamp = stamp
    mask.header.frame_id = "camera_color_optical_frame"
    old_depth = bridge.cv2_to_imgmsg(
        np.full((2, 2), 1000, dtype=np.uint16), encoding="16UC1"
    )
    old_depth.header = mask.header
    new_depth = bridge.cv2_to_imgmsg(
        np.full((2, 2), 2000, dtype=np.uint16), encoding="16UC1"
    )
    new_depth.header.frame_id = mask.header.frame_id
    new_depth.header.stamp = node.get_clock().now().to_msg()
    info = CameraInfo()
    info.header = mask.header
    info.width = info.height = 2
    info.k = [100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 1.0]

    class Transformer:
        def transform_point(self, point, *, source_frame, target_frame, stamp):
            assert stamp == mask.header.stamp
            return point

    try:
        projector._on_depth_image(old_depth)
        projector._on_depth_image(new_depth)
        projector._on_camera_info(info)
        result = projector.estimate_center(
            mask_msg=mask, transform_provider=Transformer()
        )
        assert result.center_camera[2] == 1.0
        assert result.stamp == mask.header.stamp
        mask.header.stamp.sec -= 10
        with pytest.raises(RuntimeError, match="stale"):
            projector.estimate_center(mask_msg=mask, transform_provider=Transformer())
    finally:
        projector.destroy(node)
        node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize("clock_source_change", [False, True])
def test_tf_history_clears_on_clock_discontinuity_and_keeps_static_calibration(
    clock_source_change,
):
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from rclpy.clock import ClockType
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from tf2_msgs.msg import TFMessage
    from lia_simple_pose_estimation.frame_projection import Tf2FrameTransformer

    rclpy.init()
    node = Node(
        "test_pose_tf_reset",
        parameter_overrides=[
            Parameter("use_sim_time", value=True),
        ],
    )
    transformer = Tf2FrameTransformer(node, lookup_timeout_sec=0.0)
    clock = node.get_clock()

    def at(seconds):
        return Time(seconds=seconds, clock_type=ClockType.ROS_TIME)

    def dynamic(seconds, x):
        message = TransformStamped()
        message.header.frame_id = "world"
        message.child_frame_id = "wrist_camera"
        message.header.stamp = at(seconds).to_msg()
        message.transform.rotation.w = 1.0
        message.transform.translation.x = x
        transformer.listener.callback(TFMessage(transforms=[message]))

    def point(seconds, source="wrist_camera"):
        return transformer.transform_point(
            np.zeros(3),
            source_frame=source,
            target_frame="world",
            stamp=at(seconds).to_msg(),
        )

    try:
        clock.set_ros_time_override(at(100))
        static = TransformStamped()
        static.header.frame_id = "world"
        static.child_frame_id = "tabletop"
        static.transform.rotation.w = 1.0
        static.transform.translation.z = 0.5
        transformer.listener.static_callback(TFMessage(transforms=[static]))
        dynamic(100, 10.0)
        clock.set_ros_time_override(at(101))
        dynamic(101, 12.0)
        clock.set_ros_time_override(at(101))
        np.testing.assert_allclose(point(100.5), [11.0, 0.0, 0.0])

        if clock_source_change:
            node.set_parameters([Parameter("use_sim_time", value=False)])
        else:
            clock.set_ros_time_override(at(1))
        with pytest.raises(RuntimeError, match="unavailable"):
            point(100)
        np.testing.assert_allclose(point(1, "tabletop"), [0.0, 0.0, 0.5])
        if clock_source_change:
            node.set_parameters([Parameter("use_sim_time", value=True)])
            clock.set_ros_time_override(at(1))
        dynamic(1, 1.0)
        np.testing.assert_allclose(point(1), [1.0, 0.0, 0.0])

        # A second trial must also discard history, even for a tiny rewind.
        clock.set_ros_time_override(at(0.999))
        with pytest.raises(RuntimeError, match="unavailable"):
            point(1)
        dynamic(0.999, 2.0)
        np.testing.assert_allclose(point(0.999), [2.0, 0.0, 0.0])
        np.testing.assert_allclose(point(0.999, "tabletop"), [0.0, 0.0, 0.5])

        transformer.close()
        clock.set_ros_time_override(at(0.5))
        # Closing unregisters the clock callback as well as TF subscriptions.
        np.testing.assert_allclose(point(0.999), [2.0, 0.0, 0.0])
    finally:
        transformer.close()
        node.destroy_node()
        rclpy.shutdown()

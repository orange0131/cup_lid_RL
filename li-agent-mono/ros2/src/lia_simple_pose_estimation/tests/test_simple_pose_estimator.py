from types import SimpleNamespace
from unittest.mock import Mock
import asyncio

from builtin_interfaces.msg import Time
import numpy as np
import pytest
from lia_interfaces.action import EstimateObjectPose
from vision_msgs.msg import Detection2D, ObjectHypothesisWithPose

from lia_simple_pose_estimation.mask_depth_projector import ObjectCenterObservation
from lia_simple_pose_estimation.simple_pose_estimator import (
    SimplePoseEstimator,
    effective_timeout,
    make_detection_array,
    make_pose_from_observation,
    markers_from_detection_array,
)


@pytest.mark.parametrize("outcome", ["success", "error", "canceled"])
def test_action_publishes_identical_detections_only_on_success(outcome):
    observation = ObjectCenterObservation(
        center_camera=np.array([0.1, 0.2, 0.3]),
        center_tabletop=np.array([0.4, 0.5, 0.0]),
        camera_frame="camera_color_optical_frame",
        valid_depth_points=12,
        mask_pixels=30,
        stamp=Time(sec=123, nanosec=456),
    )
    parameters = {
        "default_timeout_sec": 2.0,
        "poll_period_sec": 0.02,
        "camera_frame": "",
        "tabletop_frame": "lemon_tabletop",
        "target_frame": "lemon_tabletop",
        "base_frame": "lia_root",
        "object_size_xyz": [0.03, 0.03, 0.03],
    }
    projector = Mock()
    projector.estimate_center.return_value = observation
    if outcome == "error":
        projector.estimate_center.side_effect = RuntimeError("No valid depth")
    estimator = SimpleNamespace(
        get_parameter=lambda name: SimpleNamespace(value=parameters[name]),
        get_clock=lambda: FakeClock(),
        _rgbd_ready=lambda: True,
        mask_depth_projector=projector,
        transform_provider=None,
        detection_publisher=Mock(),
        marker_publisher=Mock(),
    )
    goal = Mock(
        request=EstimateObjectPose.Goal(), is_cancel_requested=outcome == "canceled"
    )
    goal.request.detection.id = "lemon-0"
    result = asyncio.run(SimplePoseEstimator.execute_callback(estimator, goal))

    if outcome == "success":
        assert result.success
        estimator.detection_publisher.publish.assert_called_once_with(result.detections)
        assert result.detections.header.stamp == observation.stamp
        assert result.detections.header.frame_id == "lemon_tabletop"
        assert result.detections.detections[0].id == "lemon-0"
        goal.succeed.assert_called_once()
    else:
        assert not result.success
        estimator.detection_publisher.publish.assert_not_called()
        estimator.marker_publisher.publish.assert_not_called()


class FakeClock:
    def now(self):
        return SimpleNamespace(to_msg=lambda: Time(sec=0, nanosec=0))


class RecordingTransformProvider:
    def __init__(self):
        self.calls = []

    def transform_point(
        self, point, *, source_frame: str, target_frame: str, stamp=None
    ):
        self.calls.append((source_frame, target_frame, np.asarray(point, dtype=float)))
        return np.asarray(point, dtype=float) + np.array([1.0, 2.0, 3.0])


def test_effective_timeout_uses_request_when_positive():
    assert effective_timeout(requested_timeout=1.5, default_timeout=2.0) == 1.5


def test_effective_timeout_falls_back_to_default():
    assert effective_timeout(requested_timeout=0.0, default_timeout=2.0) == 2.0


def test_make_pose_from_observation_defaults_to_tabletop_frame():
    observation = ObjectCenterObservation(
        center_camera=np.array([0.1, 0.2, 0.3]),
        center_tabletop=np.array([0.4, 0.5, 0.0]),
        camera_frame="camera_color_optical_frame",
        valid_depth_points=12,
        mask_pixels=30,
        stamp=Time(sec=123, nanosec=456),
    )

    pose = make_pose_from_observation(
        clock=FakeClock(),
        observation=observation,
        target_frame="",
        configured_camera_frame="",
        base_frame="lia_root",
        tabletop_frame="lemon_tabletop",
        transform_provider=None,
    )

    assert pose.header.stamp == observation.stamp
    assert pose.header.frame_id == "lemon_tabletop"
    assert pose.pose.position.x == 0.4
    assert pose.pose.position.y == 0.5
    assert pose.pose.position.z == 0.0
    assert pose.pose.orientation.w == 1.0


def test_make_pose_from_observation_uses_tf_for_base_frame():
    provider = RecordingTransformProvider()
    observation = ObjectCenterObservation(
        center_camera=np.array([0.1, 0.2, 0.3]),
        center_tabletop=np.array([0.4, 0.5, 0.0]),
        camera_frame="camera_color_optical_frame",
        valid_depth_points=12,
        mask_pixels=30,
        stamp=Time(sec=123, nanosec=456),
    )

    pose = make_pose_from_observation(
        clock=FakeClock(),
        observation=observation,
        target_frame="lia_root",
        configured_camera_frame="",
        base_frame="lia_root",
        tabletop_frame="lemon_tabletop",
        transform_provider=provider,
    )

    assert provider.calls[0][0:2] == ("lemon_tabletop", "lia_root")
    assert pose.header.frame_id == "lia_root"
    assert pose.pose.position.x == 1.4
    assert pose.pose.position.y == 2.5
    assert pose.pose.position.z == 3.0


def test_make_detection_array_preserves_identity_and_uses_fixed_bbox():
    observation = ObjectCenterObservation(
        center_camera=np.array([0.1, 0.2, 0.3]),
        center_tabletop=np.array([0.4, 0.5, 0.0]),
        camera_frame="camera_color_optical_frame",
        valid_depth_points=12,
        mask_pixels=30,
        stamp=Time(sec=123, nanosec=456),
    )
    pose = make_pose_from_observation(
        clock=FakeClock(),
        observation=observation,
        target_frame="",
        configured_camera_frame="",
        base_frame="lia_root",
        tabletop_frame="lemon_tabletop",
        transform_provider=None,
    )
    source = Detection2D()
    source.id = "lemon-0"
    hypothesis = ObjectHypothesisWithPose()
    hypothesis.hypothesis.class_id = "lemon"
    hypothesis.hypothesis.score = 0.9
    source.results.append(hypothesis)

    detections = make_detection_array(
        pose=pose,
        source_detection=source,
        size_xyz=(0.03, 0.03, 0.03),
    )

    assert detections.header.frame_id == "lemon_tabletop"
    assert len(detections.detections) == 1
    detection = detections.detections[0]
    assert detection.id == "lemon-0"
    assert detection.results[0].hypothesis.class_id == "lemon"
    assert detection.results[0].hypothesis.score == 0.9
    assert detection.results[0].pose.pose.position.x == 0.4
    assert detection.bbox.center.position.y == 0.5
    assert detection.bbox.size.x == 0.03
    assert detection.bbox.size.y == 0.03
    assert detection.bbox.size.z == 0.03


def test_detection_markers_replace_previous_object_and_show_label():
    pose = make_pose_from_observation(
        clock=FakeClock(),
        observation=ObjectCenterObservation(
            center_camera=np.array([0.1, 0.2, 0.3]),
            center_tabletop=np.array([0.4, -0.2, 0.03]),
            camera_frame="camera_color_optical_frame",
            valid_depth_points=12,
            mask_pixels=30,
        ),
        target_frame="lemon_tabletop",
        configured_camera_frame="",
        base_frame="lia_root",
        tabletop_frame="lemon_tabletop",
        transform_provider=None,
    )
    source = Detection2D()
    source.id = "lemon-0"
    hypothesis = ObjectHypothesisWithPose()
    hypothesis.hypothesis.class_id = "lemon"
    source.results.append(hypothesis)
    detections = make_detection_array(
        pose=pose,
        source_detection=source,
        size_xyz=(0.06, 0.05, 0.04),
    )

    markers = markers_from_detection_array(detections)

    clear, shape, label = markers.markers
    assert clear.action == clear.DELETEALL
    assert shape.header.frame_id == "lemon_tabletop"
    assert shape.type == shape.SPHERE
    assert shape.pose.position.x == 0.4
    assert (shape.scale.x, shape.scale.y, shape.scale.z) == (0.06, 0.05, 0.04)
    assert label.type == label.TEXT_VIEW_FACING
    assert label.text == "lemon"
    assert label.pose.position.z > shape.pose.position.z

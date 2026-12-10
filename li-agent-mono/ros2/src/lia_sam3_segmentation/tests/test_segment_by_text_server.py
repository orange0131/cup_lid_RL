import asyncio
from threading import Lock
from types import SimpleNamespace

import numpy as np
from sensor_msgs.msg import Image

from lia_sam3_segmentation.sam3_model import (
    InstanceSegmentationResult,
    NoInstanceFoundError,
    SegmentationResult,
)
from lia_sam3_segmentation.segment_by_text_server import SegmentByTextServer


class FakeBridge:
    def imgmsg_to_cv2(self, _msg, *, desired_encoding: str):
        assert desired_encoding == "rgb8"
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def cv2_to_imgmsg(self, image, *, encoding: str):
        assert encoding == "mono8"
        msg = Image()
        msg.height = image.shape[0]
        msg.width = image.shape[1]
        msg.encoding = encoding
        msg.step = image.shape[1]
        msg.data = image.flatten().tolist()
        return msg


class RecordingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class NoDetectionSegmenter:
    def load(self, **kwargs):
        pass

    def segment_rgb(self, _rgb, *, prompt: str, confidence: float):
        raise NoInstanceFoundError(f"no instance found for text prompt: {prompt!r}")


class NonEmptySegmenter(NoDetectionSegmenter):
    def segment_rgb(self, _rgb, *, prompt: str, confidence: float):
        mask = np.zeros((4, 5), dtype=np.uint8)
        mask[1:3, 2:5] = 255
        return SegmentationResult(mask=mask, confidence=0.82)


class MultipleInstanceSegmenter(NoDetectionSegmenter):
    def segment_instances_rgb(self, _rgb, *, prompt: str, confidence: float):
        left = np.zeros((4, 8), dtype=np.uint8)
        left[1:3, 1:3] = 255
        right = np.zeros((4, 8), dtype=np.uint8)
        right[1:4, 5:8] = 255
        return InstanceSegmentationResult(
            masks=(left, right),
            confidences=(0.71, 0.93),
        )


class RecordingGoalHandle:
    def __init__(self):
        self.request = SimpleNamespace(prompt="lemon", confidence=0.5)
        self.feedback = []
        self.succeeded = False
        self.aborted = False
        self.is_cancel_requested = False
        self.was_canceled = False

    def publish_feedback(self, feedback):
        self.feedback.append((feedback.progress, feedback.state))

    def succeed(self):
        self.succeeded = True

    def canceled(self):
        self.was_canceled = True

    def abort(self):
        self.aborted = True


class RecordingLogger:
    def __init__(self):
        self.warns = []
        self.errors = []

    def warn(self, message: str):
        self.warns.append(message)

    def error(self, message: str):
        self.errors.append(message)


class FakeServer:
    _run_goal = SegmentByTextServer._run_goal
    _execute_single = SegmentByTextServer._execute_single
    _execute_instances = SegmentByTextServer._execute_instances

    latest_color_msg = Image()
    color_topic = "/cam0/color/image_raw"
    bridge = FakeBridge()

    def __init__(self, segmenter=None):
        self._execution_lock = Lock()
        self.logger = RecordingLogger()
        self.segmenter = segmenter or NoDetectionSegmenter()
        self.mask_pub = RecordingPublisher()

    def get_parameter(self, name: str):
        defaults = {
            "default_prompt": "lemon",
            "default_confidence": 0.5,
            "mask_encoding": "mono8",
            "initial_image_timeout_sec": 30.0,
        }
        return SimpleNamespace(value=defaults[name])

    def get_logger(self):
        return self.logger

    async def _wait_for_color_image(self, _goal_handle, _feedback):
        return self.latest_color_msg


def test_missing_color_image_reports_expected_topic():
    server = FakeServer()
    server.latest_color_msg = None
    goal_handle = RecordingGoalHandle()

    result = asyncio.run(SegmentByTextServer.execute_callback(server, goal_handle))

    assert result.success is False
    assert result.error_code == 10
    assert result.message == (
        "timed out after 30s waiting for a color image on /cam0/color/image_raw"
    )
    assert server.logger.warns == [result.message]
    assert goal_handle.aborted is True


def test_prepare_loads_model_without_camera_or_goal_and_reports_failure():
    from std_srvs.srv import Trigger
    from unittest.mock import Mock

    server = FakeServer()
    server.latest_color_msg = None
    server.logger = Mock()
    server.segmenter = Mock()
    response = SegmentByTextServer.prepare(
        server, Trigger.Request(), Trigger.Response()
    )
    assert response.success and response.message == "SAM3 model loaded"
    server.segmenter.load.assert_called_once_with(confidence=0.5)
    server.segmenter.segment_rgb.assert_not_called()
    assert not server._execution_lock.locked()
    server.segmenter.load.side_effect = RuntimeError("checkpoint missing")
    response = SegmentByTextServer.prepare(
        server, Trigger.Request(), Trigger.Response()
    )
    assert not response.success and response.message == "checkpoint missing"
    assert not server._execution_lock.locked()


def test_no_detection_aborts_goal_with_business_failure():
    server = FakeServer()
    goal_handle = RecordingGoalHandle()

    result = asyncio.run(SegmentByTextServer.execute_callback(server, goal_handle))

    assert result.success is False
    assert result.error_code == 21
    assert "no instance found" in result.message
    assert goal_handle.succeeded is False
    assert goal_handle.aborted is True
    assert server.logger.warns == [result.message]
    assert server.logger.errors == []


def test_success_result_includes_detection_summary():
    server = FakeServer(segmenter=NonEmptySegmenter())
    goal_handle = RecordingGoalHandle()

    result = asyncio.run(SegmentByTextServer.execute_callback(server, goal_handle))

    assert result.success is True
    assert result.error_code == 0
    assert "mask_pixels=6" in result.message
    assert "bbox_center=(3.5, 2.0)" in result.message
    assert result.detection.id == "lemon"
    assert result.detection.header is result.segmentation_mask.header
    assert result.detection.bbox.center.position.x == 3.5
    assert result.detection.bbox.center.position.y == 2.0
    assert result.detection.bbox.size_x == 3.0
    assert result.detection.bbox.size_y == 2.0
    assert result.detection.results[0].hypothesis.class_id == "lemon"
    assert result.detection.results[0].hypothesis.score == 0.82
    assert len(server.mask_pub.messages) == 1
    assert goal_handle.succeeded is True
    assert goal_handle.aborted is False


def test_instances_result_preserves_all_candidates_without_selecting_one():
    server = FakeServer(segmenter=MultipleInstanceSegmenter())
    goal_handle = RecordingGoalHandle()

    result = asyncio.run(
        SegmentByTextServer.execute_instances_callback(server, goal_handle)
    )

    assert result.success is True
    assert result.error_code == 0
    assert "candidates=2" in result.message
    assert len(result.segmentation_masks) == 2
    assert [item.id for item in result.detections.detections] == [
        "lemon:0",
        "lemon:1",
    ]
    assert [
        item.results[0].hypothesis.score for item in result.detections.detections
    ] == [0.71, 0.93]
    assert goal_handle.succeeded is True
    assert goal_handle.aborted is False


def test_cancel_after_inference_does_not_publish_or_succeed():
    goal = RecordingGoalHandle()

    class CancelingSegmenter(NonEmptySegmenter):
        def segment_rgb(self, *args, **kwargs):
            goal.is_cancel_requested = True
            return super().segment_rgb(*args, **kwargs)

    server = FakeServer(CancelingSegmenter())
    result = asyncio.run(SegmentByTextServer.execute_callback(server, goal))
    assert result.error_code == 90 and goal.was_canceled
    assert not goal.succeeded and not server.mask_pub.messages
    assert not server._execution_lock.locked()


def test_busy_model_and_invalid_confidence_abort_without_inference():
    server = FakeServer(NonEmptySegmenter())
    server._execution_lock.acquire()
    result = asyncio.run(
        SegmentByTextServer.execute_callback(server, RecordingGoalHandle())
    )
    assert result.error_code == 30
    server._execution_lock.release()
    goal = RecordingGoalHandle()
    goal.request.confidence = float("nan")
    result = asyncio.run(SegmentByTextServer.execute_callback(server, goal))
    assert not result.success and goal.aborted
    assert not server._execution_lock.locked()


def test_ros_action_keeps_camera_callbacks_alive_and_accepts_cancel(monkeypatch):
    import threading
    import time
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from lia_interfaces.action import SegmentByText
    from lia_sam3_segmentation import segment_by_text_server as module

    monkeypatch.setattr(
        module, "Sam3TextSegmenter", lambda **kwargs: NonEmptySegmenter()
    )
    rclpy.init()
    server = SegmentByTextServer()
    client_node = Node("test_sam3_action")
    client = ActionClient(
        client_node, SegmentByText, "/lia/cut/perception/sam3_segment_by_text"
    )
    publisher = client_node.create_publisher(
        Image, "/camera/color/image_raw", qos_profile_sensor_data
    )
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(server)
    executor.add_node(client_node)
    thread = threading.Thread(target=executor.spin)
    thread.start()

    def wait(future):
        deadline = time.monotonic() + 5
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert future.done(), "ROS future timed out"
        return future.result()

    try:
        assert client.wait_for_server(timeout_sec=5)
        goal = SegmentByText.Goal(prompt="lemon", confidence=0.5)
        handle = wait(client.send_goal_async(goal))
        future = handle.get_result_async()
        # Publish after the goal is already executing and waiting for the camera.
        stamp = client_node.get_clock().now().to_msg()
        msg = Image(height=2, width=2, encoding="rgb8", step=6, data=[0] * 12)
        msg.header.stamp = stamp
        msg.header.frame_id = "camera_optical"
        deadline = time.monotonic() + 5
        while not future.done() and time.monotonic() < deadline:
            publisher.publish(msg)
            time.sleep(0.02)
        result = wait(future)
        assert result.result.success
        assert result.result.segmentation_mask.header.stamp == stamp

        server.latest_color_msg = None
        handle = wait(client.send_goal_async(goal))
        response = wait(handle.cancel_goal_async())
        assert response.goals_canceling
        result = wait(handle.get_result_async())
        assert result.status == 5  # GoalStatus.STATUS_CANCELED
        assert result.result.error_code == 90
    finally:
        executor.shutdown()
        thread.join(timeout=5)
        client.destroy()
        client_node.destroy_node()
        server.destroy_node()
        rclpy.shutdown()

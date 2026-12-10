from __future__ import annotations

import traceback
import math
import time
from threading import Lock

from cv_bridge import CvBridge
from lia_interfaces.action import SegmentByText, SegmentInstancesByText
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.task import Future
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from lia_sam3_segmentation.sam3_model import NoInstanceFoundError, Sam3TextSegmenter


class SegmentByTextServer(Node):
    """ROS action server that runs SAM3 on the latest color image."""

    def __init__(self):
        super().__init__("sam3_segment_by_text")
        self.declare_parameter(
            "action_name",
            "/lia/cut/perception/sam3_segment_by_text",
        )
        self.declare_parameter(
            "instances_action_name",
            "/lia/cut/perception/sam3_segment_instances_by_text",
        )
        self.declare_parameter("color_image_topic", "/camera/color/image_raw")
        self.declare_parameter("mask_image_topic", "/lia/cut/perception/mask")
        self.declare_parameter("mask_encoding", "mono8")
        self.declare_parameter("default_prompt", "lemon")
        self.declare_parameter("default_confidence", 0.5)
        self.declare_parameter("use_cuda_autocast", True)
        self.declare_parameter("hf_hub_offline", True)
        self.declare_parameter("model_checkpoint_path", "")
        self.declare_parameter("model_config_path", "")
        self.declare_parameter("initial_image_timeout_sec", 30.0)
        self.declare_parameter("max_image_age_sec", 1.0)
        for name in ("initial_image_timeout_sec", "max_image_age_sec"):
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if str(self.get_parameter("mask_encoding").value) != "mono8":
            raise ValueError("mask_encoding must be mono8")
        self.callback_group = ReentrantCallbackGroup()
        self._execution_lock = Lock()

        self.bridge = CvBridge()
        self.latest_color_msg: Image | None = None
        self.segmenter = Sam3TextSegmenter(
            use_cuda_autocast=bool(self.get_parameter("use_cuda_autocast").value),
            hf_hub_offline=bool(self.get_parameter("hf_hub_offline").value),
            model_checkpoint_path=str(
                self.get_parameter("model_checkpoint_path").value
            ),
            model_config_path=str(self.get_parameter("model_config_path").value),
        )

        color_topic = str(self.get_parameter("color_image_topic").value)
        self.color_topic = color_topic
        self.create_subscription(
            Image,
            color_topic,
            self._on_color_image,
            qos_profile_sensor_data,
            callback_group=self.callback_group,
        )
        self.mask_pub = self.create_publisher(
            Image,
            str(self.get_parameter("mask_image_topic").value),
            1,
        )
        self.action_server = ActionServer(
            self,
            SegmentByText,
            str(self.get_parameter("action_name").value),
            self.execute_callback,
            cancel_callback=lambda goal: CancelResponse.ACCEPT,
            callback_group=self.callback_group,
        )
        self.instances_action_server = ActionServer(
            self,
            SegmentInstancesByText,
            str(self.get_parameter("instances_action_name").value),
            self.execute_instances_callback,
            cancel_callback=lambda goal: CancelResponse.ACCEPT,
            callback_group=self.callback_group,
        )
        self.prepare_service = self.create_service(
            Trigger, "~/prepare", self.prepare, callback_group=self.callback_group
        )
        self.get_logger().info(
            "SAM3 SegmentByText server listening on "
            f"{self.get_parameter('action_name').value}; color_topic={color_topic}; "
            f"instances_action="
            f"{self.get_parameter('instances_action_name').value}; "
            f"mask_topic={self.get_parameter('mask_image_topic').value}"
        )

    def prepare(self, request, response):
        """Load the shared model without sending an inference or robot action."""
        try:
            with self._execution_lock:
                self.get_logger().info("Preparing SAM3 model")
                self.segmenter.load(
                    confidence=float(self.get_parameter("default_confidence").value)
                )
            response.success, response.message = True, "SAM3 model loaded"
        except Exception as exc:
            response.success, response.message = False, str(exc)
            self.get_logger().error(f"SAM3 preparation failed: {exc}")
        return response

    def _on_color_image(self, msg: Image) -> None:
        self.latest_color_msg = msg

    async def _execute_single(self, goal_handle):
        feedback = SegmentByText.Feedback()
        feedback.progress = 0.05
        feedback.state = "received_goal"
        goal_handle.publish_feedback(feedback)

        result = SegmentByText.Result()
        color_msg = await self._wait_for_color_image(goal_handle, feedback)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
            result.success = False
            result.error_code = 90
            result.message = "segmentation canceled"
            return result
        if color_msg is None:
            result.success = False
            result.error_code = 10
            timeout_sec = float(self.get_parameter("initial_image_timeout_sec").value)
            result.message = (
                f"timed out after {timeout_sec:g}s waiting for a color image "
                f"on {self.color_topic}"
            )
            self.get_logger().warn(result.message)
            goal_handle.abort()
            return result

        prompt = goal_handle.request.prompt or str(
            self.get_parameter("default_prompt").value
        )
        confidence = (
            float(goal_handle.request.confidence)
            if goal_handle.request.confidence > 0.0
            else float(self.get_parameter("default_confidence").value)
        )

        try:
            feedback.progress = 0.25
            feedback.state = "converting_image"
            goal_handle.publish_feedback(feedback)
            rgb = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding="rgb8")

            feedback.progress = 0.50
            feedback.state = "running_sam3"
            goal_handle.publish_feedback(feedback)
            segmentation = self.segmenter.segment_rgb(
                rgb,
                prompt=prompt,
                confidence=confidence,
            )

            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                result.success = False
                result.error_code = 90
                result.message = "segmentation canceled"
                return result

            feedback.progress = 0.90
            feedback.state = "publishing_result"
            goal_handle.publish_feedback(feedback)
            result.segmentation_mask = self.bridge.cv2_to_imgmsg(
                segmentation.mask,
                encoding=str(self.get_parameter("mask_encoding").value),
            )
            result.segmentation_mask.header = color_msg.header
            self.mask_pub.publish(result.segmentation_mask)
            detection, mask_pixels = _detection_from_mask(
                segmentation.mask,
                header=result.segmentation_mask.header,
                prompt=prompt,
                score=segmentation.confidence,
            )
            result.detection = detection
            result.success = True
            result.error_code = 0
            result.message = (
                "segmentation complete: "
                f"prompt={prompt!r}, "
                f"score={segmentation.confidence:.3f}, "
                f"mask_pixels={mask_pixels}, "
                f"bbox_center=({detection.bbox.center.position.x:.1f}, "
                f"{detection.bbox.center.position.y:.1f}), "
                f"bbox_size=({detection.bbox.size_x:.1f}, "
                f"{detection.bbox.size_y:.1f})"
            )
            goal_handle.succeed()
            return result
        except NoInstanceFoundError as exc:
            self.get_logger().warn(str(exc))
            result.success = False
            result.error_code = 21
            result.message = str(exc)
            goal_handle.abort()
            return result
        except Exception as exc:
            self.get_logger().error(traceback.format_exc())
            result.success = False
            result.error_code = 20
            result.message = str(exc)
            goal_handle.abort()
            return result

    async def _execute_instances(self, goal_handle):
        feedback = SegmentInstancesByText.Feedback()
        feedback.progress = 0.05
        feedback.state = "received_goal"
        goal_handle.publish_feedback(feedback)

        result = SegmentInstancesByText.Result()
        color_msg = await self._wait_for_color_image(goal_handle, feedback)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
            result.success = False
            result.error_code = 90
            result.message = "segmentation canceled"
            return result
        if color_msg is None:
            result.success = False
            result.error_code = 10
            timeout_sec = float(self.get_parameter("initial_image_timeout_sec").value)
            result.message = (
                f"timed out after {timeout_sec:g}s waiting for a color image "
                f"on {self.color_topic}"
            )
            self.get_logger().warn(result.message)
            goal_handle.abort()
            return result

        prompt = goal_handle.request.prompt or str(
            self.get_parameter("default_prompt").value
        )
        confidence = (
            float(goal_handle.request.confidence)
            if goal_handle.request.confidence > 0.0
            else float(self.get_parameter("default_confidence").value)
        )

        try:
            feedback.progress = 0.25
            feedback.state = "converting_image"
            goal_handle.publish_feedback(feedback)
            rgb = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding="rgb8")

            feedback.progress = 0.50
            feedback.state = "running_sam3"
            goal_handle.publish_feedback(feedback)
            instances = self.segmenter.segment_instances_rgb(
                rgb,
                prompt=prompt,
                confidence=confidence,
            )

            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                result.success = False
                result.error_code = 90
                result.message = "segmentation canceled"
                return result

            feedback.progress = 0.90
            feedback.state = "building_candidates"
            goal_handle.publish_feedback(feedback)
            detections = Detection2DArray()
            detections.header = color_msg.header
            mask_pixels = []
            for index, (mask, score) in enumerate(
                zip(instances.masks, instances.confidences, strict=True)
            ):
                mask_msg = self.bridge.cv2_to_imgmsg(
                    mask,
                    encoding=str(self.get_parameter("mask_encoding").value),
                )
                mask_msg.header = color_msg.header
                result.segmentation_masks.append(mask_msg)
                detection, pixels = _detection_from_mask(
                    mask,
                    header=mask_msg.header,
                    prompt=prompt,
                    score=score,
                    detection_id=f"{prompt}:{index}",
                )
                detections.detections.append(detection)
                mask_pixels.append(pixels)

            result.detections = detections
            result.success = True
            result.error_code = 0
            result.message = (
                "instance segmentation complete: "
                f"prompt={prompt!r}, candidates={len(mask_pixels)}, "
                f"mask_pixels={mask_pixels}"
            )
            goal_handle.succeed()
            return result
        except NoInstanceFoundError as exc:
            self.get_logger().warn(str(exc))
            result.success = False
            result.error_code = 21
            result.message = str(exc)
            goal_handle.abort()
            return result
        except Exception as exc:
            self.get_logger().error(traceback.format_exc())
            result.success = False
            result.error_code = 20
            result.message = str(exc)
            goal_handle.abort()
            return result

    async def execute_callback(self, goal_handle):
        return await self._run_goal(goal_handle, instances=False)

    async def execute_instances_callback(self, goal_handle):
        return await self._run_goal(goal_handle, instances=True)

    async def _run_goal(self, goal_handle, *, instances):
        result_type = (
            SegmentInstancesByText.Result if instances else SegmentByText.Result
        )
        if not self._execution_lock.acquire(blocking=False):
            goal_handle.abort()
            return result_type(
                success=False, error_code=30, message="SAM3 is busy; retry later"
            )
        try:
            confidence = float(goal_handle.request.confidence)
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence must be finite and between 0 and 1")
            confidence = confidence or float(
                self.get_parameter("default_confidence").value
            )
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError(
                    "default_confidence must be finite and between 0 and 1"
                )
            # Load before selecting a frame: cold model loading can take minutes.
            self.segmenter.load(confidence=confidence)
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                return result_type(
                    success=False, error_code=90, message="segmentation canceled"
                )
            callback = self._execute_instances if instances else self._execute_single
            return await callback(goal_handle)
        except Exception as exc:
            self.get_logger().error(traceback.format_exc())
            goal_handle.abort()
            return result_type(success=False, error_code=20, message=str(exc))
        finally:
            self._execution_lock.release()

    def _fresh_color_image(self):
        msg = self.latest_color_msg
        if msg is None:
            return None
        stamp_ns = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp_ns) / 1e9
        if stamp_ns > 0 and 0 <= age <= float(
            self.get_parameter("max_image_age_sec").value
        ):
            return msg
        return None

    async def _wait_for_color_image(self, goal_handle, feedback):
        msg = self._fresh_color_image()
        if msg is not None:
            return msg
        timeout_sec = float(self.get_parameter("initial_image_timeout_sec").value)
        deadline = time.monotonic() + timeout_sec
        feedback.progress = 0.10
        feedback.state = "waiting_for_fresh_color_image"
        goal_handle.publish_feedback(feedback)
        waiter = Future()

        def poll():
            if waiter.done():
                return
            msg = self._fresh_color_image()
            if goal_handle.is_cancel_requested or time.monotonic() >= deadline:
                waiter.set_result(None)
            elif msg is not None:
                waiter.set_result(msg)

        timer = self.create_timer(0.02, poll, callback_group=self.callback_group)
        try:
            return await waiter
        finally:
            self.destroy_timer(timer)

    def destroy_node(self):
        self.action_server.destroy()
        self.instances_action_server.destroy()
        return super().destroy_node()


def _detection_from_mask(
    mask,
    *,
    header,
    prompt: str,
    score: float,
    detection_id: str | None = None,
) -> tuple[Detection2D, int]:
    mask_bool = np.asarray(mask).astype(bool)
    if mask_bool.ndim == 3:
        mask_bool = mask_bool[:, :, 0]
    ys, xs = np.nonzero(mask_bool)
    if xs.size == 0:
        raise NoInstanceFoundError(
            f"SAM3 returned an empty mask for text prompt: {prompt!r}"
        )

    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())

    detection = Detection2D()
    detection.header = header
    detection.id = detection_id or prompt
    detection.bbox.center.position.x = float((x_min + x_max + 1) / 2.0)
    detection.bbox.center.position.y = float((y_min + y_max + 1) / 2.0)
    detection.bbox.center.theta = 0.0
    detection.bbox.size_x = float(x_max - x_min + 1)
    detection.bbox.size_y = float(y_max - y_min + 1)

    hypothesis = ObjectHypothesisWithPose()
    hypothesis.hypothesis.class_id = prompt
    hypothesis.hypothesis.score = float(score)
    detection.results.append(hypothesis)

    return detection, int(xs.size)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SegmentByTextServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()

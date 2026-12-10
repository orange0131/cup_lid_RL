from __future__ import annotations

import argparse
import math

from action_msgs.msg import GoalStatus
from lia_interfaces.action import EstimateObjectPose, SegmentByText
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.utilities import remove_ros_args


STATUS_NAMES = {
    GoalStatus.STATUS_UNKNOWN: "UNKNOWN",
    GoalStatus.STATUS_ACCEPTED: "ACCEPTED",
    GoalStatus.STATUS_EXECUTING: "EXECUTING",
    GoalStatus.STATUS_CANCELING: "CANCELING",
    GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED",
    GoalStatus.STATUS_CANCELED: "CANCELED",
    GoalStatus.STATUS_ABORTED: "ABORTED",
}


def main(args: list[str] | None = None) -> int:
    parsed = _parse_args(args)
    rclpy.init(args=args)
    node = Node("estimate_pose_from_segment_client")
    try:
        return _run(node, parsed)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def _parse_args(args: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Debug the real segmentation -> pose-estimation action chain by "
            "forwarding the SegmentByText mask into EstimateObjectPose."
        )
    )
    parser.add_argument("prompt", nargs="?", default="lemon")
    parser.add_argument("--target-frame", default="lia_root")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument(
        "--segment-action-name",
        default="/lia/cut/perception/sam3_segment_by_text",
    )
    parser.add_argument(
        "--pose-action-name",
        default="/lia/cut/perception/estimate_object_pose",
    )
    parser.add_argument("--command-id", default="debug_pose_from_segment")
    parser.add_argument("--timeout-sec", type=float, default=10.0)
    parser.add_argument("--pose-timeout-sec", type=float, default=2.0)
    parser.add_argument("--result-timeout-sec", type=float, default=300.0)
    parsed = parser.parse_args(_app_args(args))
    for name in ("timeout_sec", "pose_timeout_sec", "result_timeout_sec"):
        if not math.isfinite(getattr(parsed, name)) or getattr(parsed, name) <= 0:
            parser.error(f"{name} must be finite and positive")
    if not math.isfinite(parsed.confidence) or not 0 <= parsed.confidence <= 1:
        parser.error("confidence must be between 0 and 1")
    return parsed


def _app_args(args: list[str] | None) -> list[str]:
    if args is None:
        return remove_ros_args()[1:]
    return remove_ros_args(args=args)


def _run(node: Node, args: argparse.Namespace) -> int:
    segment_result, segment_status = _call_segment(node, args)
    print(_segment_summary(segment_result, status=segment_status))
    if (
        segment_status != GoalStatus.STATUS_SUCCEEDED
        or segment_result is None
        or not segment_result.success
    ):
        return 1

    pose_result, pose_status = _call_pose(
        node,
        args,
        segmentation_mask=segment_result.segmentation_mask,
        detection=segment_result.detection,
    )
    print()
    print(_pose_summary(pose_result, status=pose_status))
    if (
        pose_status == GoalStatus.STATUS_SUCCEEDED
        and pose_result is not None
        and pose_result.success
    ):
        return 0
    return 1


def _call_segment(node: Node, args: argparse.Namespace):
    client = ActionClient(node, SegmentByText, args.segment_action_name)
    if not client.wait_for_server(timeout_sec=args.timeout_sec):
        node.get_logger().error(
            f"SegmentByText action server {args.segment_action_name!r} is not available"
        )
        return None, GoalStatus.STATUS_UNKNOWN

    goal = SegmentByText.Goal()
    goal.command_id = f"{args.command_id}:segment"
    goal.prompt = args.prompt
    goal.confidence = args.confidence
    return _send_goal(
        node,
        client,
        goal,
        action_name="SegmentByText",
        timeout_sec=args.timeout_sec,
        result_timeout_sec=args.result_timeout_sec,
    )


def _call_pose(
    node: Node,
    args: argparse.Namespace,
    *,
    segmentation_mask,
    detection,
):
    client = ActionClient(node, EstimateObjectPose, args.pose_action_name)
    if not client.wait_for_server(timeout_sec=args.timeout_sec):
        node.get_logger().error(
            "EstimateObjectPose action server "
            f"{args.pose_action_name!r} is not available"
        )
        return None, GoalStatus.STATUS_UNKNOWN

    goal = EstimateObjectPose.Goal()
    goal.command_id = f"{args.command_id}:estimate_pose"
    goal.segmentation_mask = segmentation_mask
    goal.detection = detection
    goal.target_frame = args.target_frame
    goal.timeout_sec = args.pose_timeout_sec
    return _send_goal(
        node,
        client,
        goal,
        action_name="EstimateObjectPose",
        timeout_sec=args.timeout_sec,
        result_timeout_sec=args.pose_timeout_sec + args.timeout_sec,
    )


def _send_goal(
    node: Node,
    client: ActionClient,
    goal,
    *,
    action_name: str,
    timeout_sec: float = 10.0,
    result_timeout_sec: float = 300.0,
):
    send_future = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, send_future, timeout_sec=timeout_sec)
    if not send_future.done():
        node.get_logger().error(f"{action_name} goal acceptance timed out")
        return None, GoalStatus.STATUS_UNKNOWN
    goal_handle = send_future.result()
    if goal_handle is None or not goal_handle.accepted:
        node.get_logger().error(f"{action_name} goal was rejected")
        return None, GoalStatus.STATUS_UNKNOWN
    result_future = goal_handle.get_result_async()
    rclpy.spin_until_future_complete(
        node, result_future, timeout_sec=result_timeout_sec
    )
    if not result_future.done():
        cancel = goal_handle.cancel_goal_async()
        rclpy.spin_until_future_complete(node, cancel, timeout_sec=timeout_sec)
        node.get_logger().error(
            f"{action_name} result timed out; cancellation requested"
        )
        return None, GoalStatus.STATUS_UNKNOWN
    result_response = result_future.result()
    return result_response.result, result_response.status


def _segment_summary(result, *, status: int) -> str:
    if result is None:
        return "SegmentByText result: unavailable"
    mask = result.segmentation_mask
    return "\n".join(
        [
            "SegmentByText result",
            f"status: {_status_name(status)} ({status})",
            f"success: {str(result.success).lower()}",
            f"error_code: {result.error_code}",
            f"message: {result.message}",
            (
                "mask: "
                f"{mask.width}x{mask.height} {mask.encoding}, "
                f"nonzero_pixels={_count_nonzero(mask.data)}"
            ),
            f"detection_id: {result.detection.id}",
        ]
    )


def _pose_summary(result, *, status: int) -> str:
    if result is None:
        return "EstimateObjectPose result: unavailable"
    detections = result.detections.detections
    if not detections or not detections[0].results:
        return f"EstimateObjectPose result: {_status_name(status)}, error_code={result.error_code}, message={result.message}; no 3D detection hypotheses"
    detection = detections[0]
    hypothesis = max(
        detection.results,
        key=lambda candidate: candidate.hypothesis.score,
    )
    position = hypothesis.pose.pose.position
    return "\n".join(
        [
            "EstimateObjectPose result",
            f"status: {_status_name(status)} ({status})",
            f"success: {str(result.success).lower()}",
            f"error_code: {result.error_code}",
            f"message: {result.message}",
            f"detections: {len(detections)}",
            f"frame_id: {detection.header.frame_id}",
            f"detection_id: {detection.id}",
            f"class_id: {hypothesis.hypothesis.class_id}",
            f"score: {hypothesis.hypothesis.score:.4f}",
            (f"position: ({position.x:.4f}, {position.y:.4f}, {position.z:.4f})"),
            (
                "bbox_size: "
                f"({detection.bbox.size.x:.4f}, "
                f"{detection.bbox.size.y:.4f}, "
                f"{detection.bbox.size.z:.4f})"
            ),
            f"valid_depth_points: {result.valid_depth_points}",
            f"mask_pixels: {result.mask_pixels}",
        ]
    )


def _count_nonzero(data) -> int:
    return sum(1 for value in data if value != 0)


def _status_name(status: int) -> str:
    return STATUS_NAMES.get(status, "UNKNOWN")


if __name__ == "__main__":
    raise SystemExit(main())

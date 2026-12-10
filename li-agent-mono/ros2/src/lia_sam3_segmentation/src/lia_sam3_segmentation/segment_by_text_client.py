from __future__ import annotations

import argparse
import math

from action_msgs.msg import GoalStatus
from lia_interfaces.action import SegmentByText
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


def format_result_summary(result, *, status: int) -> str:
    detection = result.detection
    score = detection.results[0].hypothesis.score if detection.results else 0.0
    class_id = detection.results[0].hypothesis.class_id if detection.results else ""
    mask = result.segmentation_mask
    mask_pixels = _count_nonzero(mask.data)
    status_name = STATUS_NAMES.get(status, "UNKNOWN")

    return "\n".join(
        [
            "SegmentByText result",
            f"status: {status_name} ({status})",
            f"success: {str(result.success).lower()}",
            f"error_code: {result.error_code}",
            f"message: {result.message}",
            (
                "mask: "
                f"{mask.width}x{mask.height} {mask.encoding}, "
                f"nonzero_pixels={mask_pixels}"
            ),
            "detection:",
            f"  id: {detection.id}",
            f"  class_id: {class_id}",
            f"  score: {score:.3f}",
            f"  frame_id: {detection.header.frame_id}",
            (
                "  bbox_center_px: "
                f"({detection.bbox.center.position.x:.1f}, "
                f"{detection.bbox.center.position.y:.1f})"
            ),
            (
                "  bbox_size_px: "
                f"({detection.bbox.size_x:.1f}, {detection.bbox.size_y:.1f})"
            ),
        ]
    )


def _count_nonzero(data) -> int:
    return sum(1 for value in data if value != 0)


def main(args: list[str] | None = None) -> int:
    parsed = _parse_args(args)
    rclpy.init(args=args)
    node = Node("sam3_segment_by_text_summary_client")
    try:
        return _run(node, parsed)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def _parse_args(args: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send a SegmentByText goal and print a compact result summary."
    )
    parser.add_argument("prompt", nargs="?", default="lemon")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument(
        "--action-name",
        default="/lia/cut/perception/sam3_segment_by_text",
    )
    parser.add_argument("--command-id", default="debug_sam3_summary")
    parser.add_argument("--timeout-sec", type=float, default=10.0)
    parser.add_argument("--result-timeout-sec", type=float, default=300.0)
    parsed = parser.parse_args(
        remove_ros_args()[1:] if args is None else remove_ros_args(args=args)
    )
    for name in ("timeout_sec", "result_timeout_sec"):
        if not math.isfinite(getattr(parsed, name)) or getattr(parsed, name) <= 0:
            parser.error(f"{name} must be finite and positive")
    if not math.isfinite(parsed.confidence) or not 0 <= parsed.confidence <= 1:
        parser.error("confidence must be between 0 and 1")
    return parsed


def _run(node: Node, args: argparse.Namespace) -> int:
    client = ActionClient(node, SegmentByText, args.action_name)
    if not client.wait_for_server(timeout_sec=args.timeout_sec):
        node.get_logger().error(
            f"SegmentByText action server {args.action_name!r} is not available"
        )
        return 2

    goal = SegmentByText.Goal()
    goal.command_id = args.command_id
    goal.prompt = args.prompt
    goal.confidence = args.confidence

    send_future = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, send_future, timeout_sec=args.timeout_sec)
    if not send_future.done():
        node.get_logger().error("Timed out waiting for goal acceptance")
        return 2
    goal_handle = send_future.result()
    if goal_handle is None or not goal_handle.accepted:
        node.get_logger().error("SegmentByText goal was rejected")
        return 2

    result_future = goal_handle.get_result_async()
    rclpy.spin_until_future_complete(
        node, result_future, timeout_sec=args.result_timeout_sec
    )
    if not result_future.done():
        cancel = goal_handle.cancel_goal_async()
        rclpy.spin_until_future_complete(node, cancel, timeout_sec=args.timeout_sec)
        node.get_logger().error(
            "Timed out waiting for segmentation result; cancellation requested"
        )
        return 2
    result_response = result_future.result()
    print(format_result_summary(result_response.result, status=result_response.status))

    if (
        result_response.status == GoalStatus.STATUS_SUCCEEDED
        and result_response.result.success
    ):
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

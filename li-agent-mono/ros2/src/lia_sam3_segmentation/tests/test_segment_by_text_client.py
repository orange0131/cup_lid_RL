from action_msgs.msg import GoalStatus
from lia_interfaces.action import SegmentByText
from vision_msgs.msg import ObjectHypothesisWithPose

from lia_sam3_segmentation.segment_by_text_client import format_result_summary


def test_format_result_summary_reports_compact_business_fields():
    result = SegmentByText.Result()
    result.success = True
    result.error_code = 0
    result.message = "segmentation complete"
    result.segmentation_mask.width = 4
    result.segmentation_mask.height = 2
    result.segmentation_mask.encoding = "mono8"
    result.segmentation_mask.data = [0, 255, 0, 0, 255, 0, 0, 0]
    result.detection.header.frame_id = "cam0_color_optical_frame"
    result.detection.id = "lemon"
    result.detection.bbox.center.position.x = 58.0
    result.detection.bbox.center.position.y = 215.0
    result.detection.bbox.size_x = 76.0
    result.detection.bbox.size_y = 50.0
    hypothesis = ObjectHypothesisWithPose()
    hypothesis.hypothesis.class_id = "lemon"
    hypothesis.hypothesis.score = 0.95703125
    result.detection.results.append(hypothesis)

    summary = format_result_summary(
        result,
        status=GoalStatus.STATUS_SUCCEEDED,
    )

    assert summary == "\n".join(
        [
            "SegmentByText result",
            "status: SUCCEEDED (4)",
            "success: true",
            "error_code: 0",
            "message: segmentation complete",
            "mask: 4x2 mono8, nonzero_pixels=2",
            "detection:",
            "  id: lemon",
            "  class_id: lemon",
            "  score: 0.957",
            "  frame_id: cam0_color_optical_frame",
            "  bbox_center_px: (58.0, 215.0)",
            "  bbox_size_px: (76.0, 50.0)",
        ]
    )

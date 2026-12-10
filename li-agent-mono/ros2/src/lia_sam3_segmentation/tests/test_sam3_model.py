from types import MethodType

import numpy as np

from lia_sam3_segmentation.sam3_model import (
    InstanceSegmentationResult,
    Sam3TextSegmenter,
)


def test_explicit_checkpoint_overrides_environment(monkeypatch):
    monkeypatch.setenv("LIA_SAM3_CHECKPOINT", "/deployment/sam3.pt")
    assert Sam3TextSegmenter().model_checkpoint_path == "/deployment/sam3.pt"
    assert (
        Sam3TextSegmenter(model_checkpoint_path="/custom/sam3.pt").model_checkpoint_path
        == "/custom/sam3.pt"
    )


def test_unconfigured_checkpoint_preserves_backend_default(monkeypatch):
    monkeypatch.delenv("LIA_SAM3_CHECKPOINT", raising=False)
    assert Sam3TextSegmenter().model_checkpoint_path == ""


def test_legacy_segmentation_keeps_largest_mask_behavior():
    segmenter = Sam3TextSegmenter(use_cuda_autocast=False)
    small = np.array([[255, 0], [0, 0]], dtype=np.uint8)
    large = np.array([[255, 255], [255, 0]], dtype=np.uint8)

    def segment_instances(self, rgb_image, prompt, confidence):
        return InstanceSegmentationResult(
            masks=(small, large),
            confidences=(0.95, 0.75),
        )

    segmenter.segment_instances_rgb = MethodType(segment_instances, segmenter)

    result = segmenter.segment_rgb(
        np.zeros((2, 2, 3), dtype=np.uint8),
        prompt="tomato",
        confidence=0.5,
    )

    assert result.mask is large
    assert result.confidence == 0.75

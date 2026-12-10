"""A render tolerance must still reject wrong channels and wrong camera images."""

import numpy as np
import pytest
from lia_robodojo.replay import compare_rgb


def test_render_variation_does_not_hide_rgb_channel_swaps_or_camera_mismatch():
    rgb = np.tile(np.array([30, 80, 170], dtype=np.uint8), (480, 640, 1))
    noisy = rgb.copy()
    noisy[::2, :, :] += 1
    assert compare_rgb(rgb, noisy, "isaac61")["mean_abs"] < 1
    with pytest.raises(ValueError, match="RGB"):
        compare_rgb(rgb, rgb[:, :, ::-1], "isaac61")
    with pytest.raises(ValueError, match="RGB"):
        compare_rgb(rgb, np.full_like(rgb, 80), "isaac61")
    with pytest.raises(ValueError, match="shape"):
        compare_rgb(rgb, rgb[:100], "isaac61")

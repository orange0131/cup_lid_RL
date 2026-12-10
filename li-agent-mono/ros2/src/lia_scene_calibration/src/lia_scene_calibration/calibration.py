"""Compatibility imports; shared calibration mathematics lives in lia-robots."""

from lia_robots.calibration.legacy import (
    Calibration,
    load_calibration,
    tabletop_basis,
    tabletop_to_base,
    base_to_tabletop,
    camera_to_base,
    base_to_camera,
    tabletop_to_camera,
    camera_to_tabletop,
    quaternion_xyzw_to_matrix,
    matrix_to_quaternion_xyzw,
)

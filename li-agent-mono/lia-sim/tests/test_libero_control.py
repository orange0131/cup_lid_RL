import numpy as np
from lia_sim.libero_isaac.control import (
    quaternion_rotvec,
    rotation_vector_matrix,
    quaternion_matrix,
)


def test_training_axis_angle_keeps_source_branch_across_pi():
    # Panda's measured hand is near pi. q and -q must produce the source
    # positive-x branch, including angles above pi, rather than jump to -pi.
    for angle in (np.pi - 0.01, np.pi + 0.01):
        q = np.array([np.cos(angle / 2), np.sin(angle / 2), 0, 0])
        np.testing.assert_allclose(quaternion_rotvec(q), [angle, 0, 0], atol=1e-12)
        np.testing.assert_allclose(quaternion_rotvec(-q), [angle, 0, 0], atol=1e-12)
        np.testing.assert_allclose(
            rotation_vector_matrix(quaternion_rotvec(q)),
            quaternion_matrix(q),
            atol=1e-12,
        )


def test_positive_trace_selects_w_branch_even_when_xyz_is_larger():
    angle = 1.9
    q = np.array([np.cos(angle / 2), -np.sin(angle / 2), 0, 0])
    np.testing.assert_allclose(quaternion_rotvec(q), [-angle, 0, 0], atol=1e-12)

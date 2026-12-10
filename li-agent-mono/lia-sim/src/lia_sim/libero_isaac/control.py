"""NumPy operational-space servo, adapted from robosuite 1.4 (MIT).

Source: fbee5844ff5632f5b5698e204ec5357ca50be0df, controllers/osc.py
and utils/control_utils.py. This is an actuator controller, not a task policy.
"""

import numpy as np


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rotation_vector_matrix(v):
    angle = np.linalg.norm(v)
    if angle < 1e-10:
        return np.eye(3) + skew(v)
    k = skew(v / angle)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def quaternion_matrix(q):
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def quaternion_product(left, right):
    w, v = left[0], np.asarray(left[1:])
    t, u = right[0], np.asarray(right[1:])
    return np.concatenate(([w * t - v @ u], w * u + t * v + np.cross(v, u)))


def quaternion_rotvec(q):
    q = np.asarray(q, dtype=float) / np.linalg.norm(q)
    # Match the source matrix->quaternion branches: positive w when trace>0,
    # otherwise a positive dominant xyz component. For the near-pi hand, w>=0
    # flips the observed axis and creates a discontinuity absent in training.
    branch = 0 if 4 * q[0] * q[0] - 1 > 0 else 1 + np.argmax(np.abs(q[1:]))
    if q[branch] < 0:
        q = -q
    magnitude = np.linalg.norm(q[1:])
    return (
        2 * q[1:]
        if magnitude < 1e-10
        else q[1:] * (2 * np.arctan2(magnitude, q[0]) / magnitude)
    )


def servo(
    q,
    qvel,
    initial,
    mass,
    jacobian,
    position,
    orientation,
    goal_position,
    goal_orientation,
    compensation,
):
    inverse_mass = np.linalg.inv(mass)
    jpos, jori = jacobian[:3], jacobian[3:]
    lambda_full = np.linalg.pinv(jacobian @ inverse_mass @ jacobian.T)
    lambda_pos = np.linalg.pinv(jpos @ inverse_mass @ jpos.T)
    lambda_ori = np.linalg.pinv(jori @ inverse_mass @ jori.T)
    nullspace = np.eye(7) - inverse_mass @ jacobian.T @ lambda_full @ jacobian
    orientation_error = 0.5 * sum(
        np.cross(orientation[:, i], goal_orientation[:, i]) for i in range(3)
    )
    velocity = jacobian @ qvel
    force = 150 * (goal_position - position) - 2 * np.sqrt(150) * velocity[:3]
    torque = 150 * orientation_error - 2 * np.sqrt(150) * velocity[3:]
    effort = (
        jacobian.T @ np.concatenate((lambda_pos @ force, lambda_ori @ torque))
        + compensation
    )
    effort += nullspace.T @ mass @ (10 * (initial - q) - 2 * np.sqrt(10) * qvel)
    return np.clip(effort, [-87] * 4 + [-12] * 3, [87] * 4 + [12] * 3)

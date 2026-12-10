import numpy as np
import pytest

from lia_robots.core.motion import MotionLimits, Trajectory


def test_timing_bounds_hold_between_knots_and_at_rest():
    limits = MotionLimits(velocity=(0.4, 0.2), acceleration=(0.7, 0.3))
    path = np.array([[0.0, 0.0], [0.8, -0.2], [0.3, 0.4]])
    trajectory = Trajectory.from_path(("a", "b"), path, limits, model_digest="model")
    assert trajectory.times[0] == 0 and np.all(np.diff(trajectory.times) > 0)
    for time in np.linspace(0, trajectory.duration, 2001):
        q, v, a = trajectory.sample(time)
        assert np.all(abs(v) <= np.array(limits.velocity) + 1e-10)
        assert np.all(abs(a) <= np.array(limits.acceleration) + 1e-10)
    for time, expected in zip(trajectory.times, path):
        q, v, a = trajectory.sample(time)
        np.testing.assert_allclose(q, expected, atol=1e-12)
        np.testing.assert_allclose(v, 0, atol=1e-12)
        np.testing.assert_allclose(a, 0, atol=1e-12)
    np.testing.assert_array_equal(trajectory.sample(-1)[0], path[0])
    np.testing.assert_array_equal(
        trajectory.sample(trajectory.duration + 1)[0], path[-1]
    )


def test_stationary_path_and_immutable_trajectory():
    path = np.array([[0.1], [0.1]])
    trajectory = Trajectory.from_path(
        ("a",), path, MotionLimits(1.0, 1.0), model_digest="m"
    )
    path[:] = 9
    assert trajectory.duration == 0
    np.testing.assert_array_equal(trajectory.sample(0)[0], [0.1])
    with pytest.raises(ValueError):
        trajectory.positions[0, 0] = 3
    with pytest.raises(ValueError):
        trajectory.positions.setflags(write=True)


@pytest.mark.parametrize(
    "velocity,acceleration", [(0, 1), (-1, 1), (1, np.nan), (np.inf, 1)]
)
def test_invalid_limits(velocity, acceleration):
    with pytest.raises(ValueError):
        MotionLimits(velocity, acceleration)


@pytest.mark.parametrize("path", [[], [[np.nan]], [[0, 1]], [[0], [np.inf]]])
def test_invalid_path(path):
    with pytest.raises(ValueError):
        Trajectory.from_path(("a",), path, MotionLimits(1.0, 1.0), model_digest="m")


def test_native_derivatives_and_nonuniform_times_are_preserved():
    times = np.array([0.0, 0.3, 2.0])
    positions = (times**3)[:, None]
    velocities = (3 * times**2)[:, None]
    accelerations = (6 * times)[:, None]
    trajectory = Trajectory(
        ("a",),
        times,
        positions,
        "m",
        velocities=velocities,
        accelerations=accelerations,
    )
    for t in np.linspace(0, 2, 31):
        q, v, a = trajectory.sample(t)
        np.testing.assert_allclose(
            [q[0], v[0], a[0]], [t**3, 3 * t * t, 6 * t], atol=1e-10
        )
    np.testing.assert_array_equal(trajectory.times, times)
    np.testing.assert_array_equal(trajectory.velocities, velocities)
    with pytest.raises(ValueError):
        trajectory.velocities.setflags(write=True)


def test_interpolation_uses_available_derivatives_and_detects_internal_extrema():
    linear = Trajectory(("a",), [0.0, 2.0], [[0.0], [1.0]], "m")
    np.testing.assert_allclose(np.array(linear.sample(0.5)).ravel(), [0.25, 0.5, 0.0])
    cubic = Trajectory(
        ("a",), [0.0, 1.0], [[0.0], [0.0]], "m", velocities=[[4.0], [-4.0]]
    )
    np.testing.assert_allclose(cubic.sample(0.5)[0], [1.0])
    np.testing.assert_allclose(cubic.bounds(), [[0.0], [1.0]])
    np.testing.assert_allclose(cubic.bounds(1), [[-4.0], [4.0]])
    np.testing.assert_allclose(cubic.sample(2)[1], [0.0])


@pytest.mark.parametrize(
    "velocities,accelerations",
    [
        (None, [[0.0], [0.0]]),
        ([[0.0]], None),
        ([[0.0], [np.nan]], None),
    ],
)
def test_invalid_native_derivatives(velocities, accelerations):
    with pytest.raises(ValueError):
        Trajectory(
            ("a",),
            [0.0, 1.0],
            [[0.0], [1.0]],
            "m",
            velocities=velocities,
            accelerations=accelerations,
        )

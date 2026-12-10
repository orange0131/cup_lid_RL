import numpy as np
from lia_libero.task import ReleasedOn


def state(time, *, contact=True, released=True):
    return {
        "time_s": time,
        "object_positions": np.array([[0, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0.95]]),
        "bowl_plate_contact_force": np.array([[[0, 0, 1 if contact else 0]]]),
        "q": np.array([0] * 7 + [0.03 if released else 0.01, -0.03]),
        "libero_state": np.array([0, 0, 1.2, 0, 0, 0, 0, 0]),
    }


def test_release_must_remain_in_contact_for_half_second_of_source_time():
    task = ReleasedOn()
    assert not task.evaluate(state(1.0))["task_success"]
    assert not task.evaluate(state(1.49))["task_success"]
    assert task.evaluate(state(1.5))["task_success"]


def test_contact_loss_between_observations_resets_stability():
    task = ReleasedOn()
    task.evaluate(state(0.0))
    task.evaluate(state(0.49, contact=False))
    assert not task.evaluate(state(0.5))["task_success"]
    assert not task.evaluate(state(0.999))["task_success"]
    assert task.evaluate(state(1.0))["task_success"]

"""Clock regression from the actual TaskEnv / IsaacRLEnv ownership boundary."""

from types import SimpleNamespace

import numpy as np
import pytest

from lia_robodojo.contracts import CAMERAS, STATE_SHAPES
from lia_robodojo.native import NativeBackend


def test_observation_uses_inner_simulator_physics_clock():
    backend = NativeBackend.__new__(NativeBackend)
    # RoboDojo TaskEnv owns the gym IsaacRLEnv in .sim; the counter and dt
    # belong there. The outer environment has neither property.
    backend.env = SimpleNamespace(
        sim=SimpleNamespace(_sim_step_counter=303, physics_dt=0.004),
        robot_manager=SimpleNamespace(robot_list=[]),
    )
    backend.description = {"cameras": {name: [2, 3, 3] for name in CAMERAS}}
    raw = {
        "state": {name: np.zeros(shape) for name, shape in STATE_SHAPES.items()},
        "vision": {
            name: {"color": np.zeros((2, 3, 3), dtype=np.uint8)} for name in CAMERAS
        },
        "instruction": "Synthetic clock regression fixture",
    }
    observation = backend._observation(raw)
    assert observation["state_time"] == pytest.approx(1.212)
    assert set(observation["image_times"].values()) == {observation["state_time"]}
    assert backend._physics_count() == 303

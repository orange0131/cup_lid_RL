import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from lia_policies.pi05_single_franka.home import HomeConfig, home_plan
from lia_policies.pi05_single_franka.protocol import JOINT_NAMES


def space(labels=JOINT_NAMES):
    return NS(
        shape=(7,),
        semantics=NS(dim_labels=labels, control_mode="joint_pos"),
        low=np.full(7, -3.0),
        high=np.full(7, 3.0),
    )


def test_recorded_target_is_ordered_in_radians_and_cosine_timing_is_preserved(tmp_path):
    target = (0.4, 0.48, -0.45, -2.1, -1.27, 2.32, 1.72)
    path = tmp_path / "home.json"
    path.write_text(
        json.dumps(
            {
                "schema": "mix_drinks/drag_teaching_home/v1",
                "side": "left",
                "joint_position_rad": target,
            }
        )
    )
    cfg = HomeConfig.from_file(path)
    np.testing.assert_allclose(cfg.body_target(space(JOINT_NAMES[::-1])), target[::-1])
    initial = np.array(target) + 0.2
    plan = home_plan(initial, cfg, space(), control_hz=20.0)
    assert len(plan.times) == 161
    assert plan.times[-1] == 8.0
    assert plan.duration_s == 8.02
    np.testing.assert_allclose(plan.positions[0], initial)
    np.testing.assert_allclose(plan.positions[-1], target)
    np.testing.assert_allclose(plan.positions[80], (initial + target) / 2)
    speeds = abs(np.diff(plan.positions, axis=0)) / np.diff(plan.times)[:, None]
    assert speeds.max() < 0.04


@pytest.mark.parametrize(
    "values",
    [
        {"side": "right", "joint_position_rad": [0] * 7},
        {"side": "left", "joint_position_rad": [0] * 6},
        {"side": "left", "joint_position_rad": [float("nan")] * 7},
        {
            "side": "left",
            "joint_position_rad": [0] * 7,
            "joint_names": JOINT_NAMES[::-1],
        },
    ],
)
def test_invalid_home_files_fail_before_motion(tmp_path, values):
    path = tmp_path / "home.json"
    path.write_text(
        json.dumps({"schema": "mix_drinks/drag_teaching_home/v1", **values})
    )
    with pytest.raises(ValueError):
        HomeConfig.from_file(path)


@pytest.mark.parametrize(
    "options",
    [
        {"duration_s": 0},
        {"duration_s": 121},
        {"tolerance_rad": -0.01},
        {"timeout_s": float("inf")},
    ],
)
def test_invalid_home_parameters(options):
    with pytest.raises(ValueError):
        HomeConfig((0,) * 7, **options)


def test_home_target_cannot_bypass_device_joint_limits():
    with pytest.raises(ValueError, match="device joint limits"):
        HomeConfig((4,) * 7).body_target(space())


def test_home_holds_other_measured_joints_in_named_order():
    labels = tuple(f"hand_{i}" for i in range(22)) + JOINT_NAMES[::-1]
    action_space = NS(
        shape=(29,),
        semantics=NS(dim_labels=labels, control_mode="joint_pos"),
        low=np.full(29, -3.0),
        high=np.full(29, 3.0),
    )
    initial = np.linspace(0.0, 0.28, 29)
    target = (
        0.077267677,
        0.638628066,
        -0.579041183,
        -1.976946950,
        0.110427767,
        2.317985058,
        1.204886079,
    )
    with pytest.raises(ValueError, match="explicit hold"):
        HomeConfig(target).body_target(action_space)
    cfg = HomeConfig(target, hold_other_joints=True)
    with pytest.raises(ValueError, match="measured positions"):
        cfg.body_target(action_space)
    plan = home_plan(initial, cfg, action_space, control_hz=30)
    assert len(plan.times) == 241 and plan.times[-1] == 8.0
    np.testing.assert_allclose(plan.positions[:, :22], np.tile(initial[:22], (241, 1)))
    np.testing.assert_allclose(plan.positions[-1, 22:], target[::-1])
    np.testing.assert_array_equal(initial, np.linspace(0.0, 0.28, 29))
    invalid = initial.copy()
    invalid[0] = 4.0
    with pytest.raises(ValueError, match="held joint position"):
        home_plan(invalid, cfg, action_space, control_hz=30)

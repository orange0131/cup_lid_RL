import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lia_policies.lemon_cut.moveit import motion_request
from lia_policies.lemon_cut.planning import resolve_targets


def request(data, stage, *, velocities=None):
    names = data.trajectory.joint_names
    return motion_request(
        data,
        dict.fromkeys(names, (-10.0, 10.0)),
        dict.fromkeys(names, 0.0),
        dict.fromkeys(names, 0.0) if velocities is None else velocities,
        stage,
        dict.fromkeys(
            (
                "lemon_pregrasp",
                "lemon_grasp",
                "lemon_lift",
                "knife_above",
                "knife_pregrasp",
                "knife_grasp",
                "knife_lift",
            ),
            np.eye(4),
        ),
    )


@pytest.mark.parametrize(
    "stage,group,linear",
    [
        ("lemon_pregrasp", "left_arm", False),
        ("lemon_grasp", "left_arm", True),
        ("lemon_lift", "left_arm", True),
        ("knife_above", "right_arm", False),
        ("knife_pregrasp", "right_arm", False),
        ("knife_grasp", "right_arm", True),
        ("knife_lift", "right_arm", True),
    ],
)
def test_motion_intent_preserves_profile_semantics(data, stage, group, linear):
    result = request(data, stage)
    profile = data.config["planning"]["profiles"][group]
    assert result["group"] == group
    assert result["pipeline"] == (
        "pilz_industrial_motion_planner" if linear else "ompl"
    )
    assert result["planner"] == ("LIN" if linear else "RRTConnectkConfigDefault")
    assert result["planning_time_s"] == profile["allowed_planning_time"]
    assert result["attempts"] == profile["num_planning_attempts"]
    assert result["velocity_scale"] == profile["max_velocity_scaling"]
    assert result["acceleration_scale"] == profile["max_acceleration_scaling"]
    if linear:
        assert result["seed"] is None


def test_joint_goals_and_supplied_seed_preserved(data):
    assert tuple(request(data, "lemon_pregrasp")["seed"].values()) == tuple(
        data.config["lemon"]["pregrasp_target"]["ik_seed_qpos"]
    )
    assert tuple(request(data, "lemon_place")["goal"].values()) == tuple(
        data.config["lemon"]["place_qpos"]
    )
    for stage, source in [
        ("cut_alignment", data.trajectory),
        ("post_push_cut_alignment", data.post_push_trajectory),
    ]:
        result = request(data, stage)
        assert result["group"] == "both_arms"
        assert result["goal"] == dict(
            zip(source.joint_names, source.points[0].positions)
        )
        assert result["velocity_scale"] == 0.1


def test_lin_rejects_missing_or_moving_velocity(data):
    for velocities in ({}, dict.fromkeys(data.trajectory.joint_names, 0.11)):
        with pytest.raises(ValueError, match="stationary"):
            request(data, "lemon_lift", velocities=velocities)


def test_targets_use_named_position_orientation_and_offset_frames(data):
    def pose(xyz, axis, angle):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_euler(axis, angle).as_matrix()
        matrix[:3, 3] = xyz
        return matrix

    transforms = {
        "lemon_tabletop": pose((10.0, 20.0, 30.0), "z", 0.4),
        "left_fr3v2_link0": pose((1.0, 2.0, 3.0), "x", 0.2),
        "right_fr3v2_link0": pose((-1.0, -2.0, -3.0), "y", -0.2),
    }
    center = np.array((0.1, 0.2, 0.3))
    result = resolve_targets(
        data.config, center, "lia_root", lambda target, source: transforms[source]
    )
    grasp = data.config["lemon"]["grasp_target"]
    expected = (
        center
        + transforms["lemon_tabletop"][:3, :3] @ grasp["pose"]["xyz"]
        + grasp["offsets"][0]["xyz"]
    )
    np.testing.assert_allclose(result["lemon_grasp"][:3, 3], expected)
    np.testing.assert_allclose(
        result["lemon_pregrasp"][:3, 3] - expected, [0.0, 0.0, 0.1], atol=1e-12
    )
    rotation = (
        transforms["left_fr3v2_link0"][:3, :3]
        @ Rotation.from_quat(grasp["pose"]["orientation_xyzw"]).as_matrix()
    )
    np.testing.assert_allclose(result["lemon_grasp"][:3, :3], rotation)
    knife = data.config["knife"]["grasp_target"]["pose"]
    expected = (
        transforms["right_fr3v2_link0"][:3, :3] @ knife["xyz"]
        + transforms["right_fr3v2_link0"][:3, 3]
    )
    np.testing.assert_allclose(result["knife_grasp"][:3, 3], expected)

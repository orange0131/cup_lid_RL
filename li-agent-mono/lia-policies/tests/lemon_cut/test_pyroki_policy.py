from copy import deepcopy
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lia_policies.lemon_cut import (
    LemonCutPolicy,
    MoveItLemonCutPolicy,
    PyrokiLemonCutPolicy,
)
from lia_policies.lemon_cut.planning import resolve_targets
from lia_policies.lemon_cut.policy import STAGES, PolicyCancelled
from .test_policy import Gains, Hands, MockRobot, run


class Trajectory:
    def __init__(self, joints, start, goal):
        self.joints, self.start, self.goal = joints, np.asarray(start), np.asarray(goal)
        self.duration, self.model_digest = 0.15, "test-model"

    def sample(self, time):
        return (
            self.start + (self.goal - self.start) * min(time / self.duration, 1.0),
            np.zeros(len(self.joints)),
            np.zeros(len(self.joints)),
        )


class Pyroki:
    def __init__(self, data):
        profiles = data.config["planning"]["profiles"]
        self.chains = {
            name: SimpleNamespace(
                name=name,
                joints=tuple(profiles[name]["joint_names"]),
                urdf_joints=tuple(profiles[name]["joint_names"]),
                base=name + "_base",
                tip=profiles[name]["end_effector_link"],
            )
            for name in ("left_arm", "right_arm")
        }
        self.model = SimpleNamespace(
            chains=tuple(self.chains.values()),
            state=lambda values: dict(values),
            digest="test-model",
        )
        self.joint_limits = dict.fromkeys(data.trajectory.joint_names, (-10.0, 10.0))
        self.calls = []

    def plan(
        self,
        chain,
        start,
        goal,
        *,
        limits,
        seed,
        joint_bounds,
        velocity_scale,
        acceleration_scale,
    ):
        names = (chain,) if isinstance(chain, str) else chain
        joints = tuple(j for name in names for j in self.chains[name].joints)
        target = (
            [goal[name] for name in joints]
            if isinstance(goal, dict)
            else np.zeros(len(joints))
        )
        self.calls.append(
            dict(
                chain=chain,
                start=start,
                goal=goal,
                limits=limits,
                seed=seed,
                joint_bounds=joint_bounds,
                velocity_scale=velocity_scale,
                acceleration_scale=acceleration_scale,
            )
        )
        return Trajectory(joints, [start[n] for n in joints], target)


def setup(data, **options):
    config = deepcopy(data.config)
    config["lemon"]["place_qpos"] = [0.0] * 7
    data = replace(data, config=config)
    robot, motion, gains = MockRobot(data), Pyroki(data), Gains()
    captures = []

    def perceive(config, observation):
        captures.append(config)
        return dict.fromkeys(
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
        )

    limits = options.pop("limits", SimpleNamespace(velocity=0.5, acceleration=0.8))
    policy = PyrokiLemonCutPolicy(
        robot.info,
        data=data,
        perception=SimpleNamespace(resolve=perceive),
        motion=motion,
        hands=Hands(),
        gains=gains,
        limits=limits,
        **options,
    )
    return policy, robot, captures


def test_both_policy_entries_and_pyroki_complete_flow(data):
    assert LemonCutPolicy is MoveItLemonCutPolicy
    policy, robot, captures = setup(data)
    result = run(policy, robot)
    assert result["completed_stages"] == list(STAGES)
    assert policy.info.name == "lemon_cut_pyroki"
    assert captures[0]["lemon"]["output_frame"] == "left_arm_base"
    assert captures[0]["knife"]["output_frame"] == "right_arm_base"
    assert data.config["lemon"]["output_frame"] == "lia_root"
    assert all(call["limits"] is policy.limits for call in policy.motion.calls)
    np.testing.assert_array_equal(
        policy.motion.calls[0]["seed"],
        data.config["lemon"]["pregrasp_target"]["ik_seed_qpos"],
    )
    assert policy.motion.calls[1]["seed"] is None
    for stage, source in [
        ("cut_playback", data.trajectory),
        ("post_push_cut", data.post_push_trajectory),
    ]:
        samples = [
            a
            for _, a in robot.actions
            if a.meta["stage"] == stage and "point_index" in a.meta
        ]
        assert len(samples) == len(source.points)
        for action, point in zip(samples, source.points, strict=True):
            np.testing.assert_array_equal(action.data[:14], point.positions)


def test_single_arm_keeps_other_arm_and_alignment_uses_both(data):
    policy, robot, _ = setup(data)
    robot.positions[7:14] = 0.1
    run(policy, robot)
    for _, action in robot.actions:
        if action.meta["stage"] in (
            "lemon_pregrasp",
            "lemon_grasp",
            "lemon_lift",
            "lemon_place",
        ):
            np.testing.assert_array_equal(action.data[7:14], np.full(7, 0.1))
    policy, robot, _ = setup(data)
    policy._observe(robot.observe())
    policy._measured[:14] = 0.1
    trajectory = policy._trajectory_for("cut_alignment", {})
    call = policy.motion.calls[-1]
    assert call["chain"] == ("left_arm", "right_arm")
    assert call["goal"] == dict(
        zip(data.trajectory.joint_names, data.trajectory.points[0].positions)
    )
    assert call["velocity_scale"] == 0.1
    np.testing.assert_array_equal(trajectory.start, np.full(14, 0.1))


def test_pyroki_does_not_require_moveit_configuration(data):
    config = deepcopy(data.config)
    config["planning"].pop("pipeline_id")
    for profile in config["planning"]["profiles"].values():
        for key in (
            "planning_group",
            "pipeline_id",
            "planner_id",
            "cartesian_line_pipeline_id",
            "cartesian_line_planner_id",
            "allowed_planning_time",
            "num_planning_attempts",
        ):
            profile.pop(key, None)
    policy, robot, _ = setup(replace(data, config=config))
    assert run(policy, robot)["sequence_complete"]


@pytest.mark.parametrize("name", ["velocity", "acceleration"])
@pytest.mark.parametrize("size", [7, 14])
def test_pyroki_policy_requires_scalar_limits_before_starting(data, name, size):
    limits = SimpleNamespace(velocity=0.5, acceleration=0.8)
    setattr(limits, name, np.ones(size))
    with pytest.raises(ValueError, match="scalar"):
        setup(data, limits=limits)


@pytest.mark.parametrize("cancel", [False, True])
def test_pyroki_failure_or_cancellation_stops_before_actions(data, cancel):
    event = Event()
    policy, robot, _ = setup(data, cancelled=event)
    original = policy.motion.plan

    def fail(*args, **kwargs):
        if cancel:
            event.set()
            return original(*args, **kwargs)
        raise ValueError("no solution")

    policy.motion.plan = fail
    with pytest.raises(PolicyCancelled if cancel else ValueError):
        run(policy, robot)
    assert policy.stage == "lemon_pregrasp"
    assert not any("plan_time_s" in action.meta for _, action in robot.actions)


def test_changing_output_frames_preserves_physical_targets(data):
    policy, _, _ = setup(data)
    frames = {}
    for index, frame in enumerate(
        (
            "lia_root",
            "left_arm_base",
            "right_arm_base",
            "lemon_tabletop",
            "left_fr3v2_link0",
            "right_fr3v2_link0",
        )
    ):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", 0.2 * index).as_matrix()
        pose[:3, 3] = [0.1 * index, -0.2 * index, 0.05 * index]
        frames[frame] = pose
    lookup = lambda output, source: np.linalg.inv(frames[output]) @ frames[source]
    original = resolve_targets(data.config, [0.1, 0.2, 0.3], "lia_root", lookup)
    converted = resolve_targets(policy.data.config, [0.1, 0.2, 0.3], "lia_root", lookup)
    for stage, pose in original.items():
        base = "left_arm_base" if stage.startswith("lemon") else "right_arm_base"
        np.testing.assert_allclose(
            frames[base] @ converted[stage], frames["lia_root"] @ pose, atol=1e-12
        )

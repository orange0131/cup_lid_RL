import numpy as np
import pytest

pytest.importorskip("pyroki")

from lia_robots.core.embodiment import Chain, Model
from lia_robots.core.kinematics import IKError
from lia_robots.core.motion import MotionLimits, PlanningError
from lia_robots.robots.mock import MockEmbodiment
from lia_robots.planning.pyroki import Pyroki


@pytest.fixture(scope="module")
def solver():
    return Pyroki(MockEmbodiment().model)


def test_planar_fk_matches_analytic_geometry(solver):
    q = np.array([0.4, -0.7])
    pose = solver.fk("arm", q)
    np.testing.assert_allclose(
        pose[:3, 3],
        [
            0.3 * np.cos(q[0]) + 0.25 * np.cos(sum(q)),
            0.3 * np.sin(q[0]) + 0.25 * np.sin(sum(q)),
            0,
        ],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        pose[:2, :2],
        [[np.cos(sum(q)), -np.sin(sum(q))], [np.sin(sum(q)), np.cos(sum(q))]],
        atol=1e-6,
    )


def test_ik_reaches_target_from_different_seed(solver):
    target = solver.fk("arm", [0.4, -0.7])
    q = solver.ik("arm", target, [0.1, -0.2])
    np.testing.assert_allclose(solver.fk("arm", q), target, atol=1e-4)


def test_unreachable_pose_fails(solver):
    target = np.eye(4)
    target[0, 3] = 5
    with pytest.raises(IKError):
        solver.ik("arm", target, [0.0, 0.0])


def test_joint_and_pose_plans_preserve_measured_start(solver):
    start = {"shoulder": 0.1, "elbow": -0.2}
    target = np.array([0.4, -0.7])
    limits = MotionLimits(0.5, 0.8)
    for goal in (target, solver.fk("arm", target)):
        trajectory = solver.plan("arm", start, goal, limits=limits)
        np.testing.assert_array_equal(trajectory.positions[0], [0.1, -0.2])
        np.testing.assert_allclose(
            solver.fk("arm", trajectory.positions[-1]),
            solver.fk("arm", target),
            atol=1e-4,
        )
        assert trajectory.model_digest == solver.model.digest
        assert trajectory.joints == ("shoulder", "elbow")
        assert trajectory.duration > 0


@pytest.mark.parametrize(
    "start",
    [
        {},
        {"shoulder": 0},
        {"shoulder": 0, "elbow": float("nan")},
        {"shoulder": 3, "elbow": 0},
        {"shoulder": 0, "elbow": 0, "typo": 1},
    ],
)
def test_bad_start_is_rejected(solver, start):
    with pytest.raises(ValueError):
        solver.plan("arm", start, [0, 0], limits=MotionLimits(1.0, 1.0))


def test_bad_pose_is_rejected(solver):
    pose = np.eye(4)
    pose[0, 0] = 2
    with pytest.raises(ValueError):
        solver.ik("arm", pose, [0, 0])


def test_unknown_chain_is_rejected(solver):
    with pytest.raises(ValueError, match="chain"):
        solver.fk("missing", [0, 0])


def test_alias_mapping_and_fixed_tip_transform():
    original = MockEmbodiment().model
    model = Model(
        original.urdf, (Chain("arm", "base", "tcp", ("a", "b"), ("shoulder", "elbow")),)
    )
    solver = Pyroki(model)
    np.testing.assert_allclose(solver.fk("arm", [0, 0])[:3, 3], [0.55, 0, 0], atol=1e-6)
    assert solver.plan(
        "arm", {"shoulder": 0, "elbow": 0}, [0.2, -0.4], limits=MotionLimits(1, 1)
    ).joints == ("a", "b")


def test_incomplete_chain_is_rejected():
    original = MockEmbodiment().model
    with pytest.raises(ValueError, match="chain"):
        Pyroki(
            Model(original.urdf, (Chain("arm", "base", "tcp", ("elbow",), ("elbow",)),))
        )


def test_seed_selects_ik_without_replacing_measured_start(solver):
    start = {"shoulder": 0.1, "elbow": -0.2}
    seed = [0.4, -0.7]
    target = solver.fk("arm", seed)
    trajectory = solver.plan(
        "arm",
        start,
        target,
        seed=seed,
        limits=MotionLimits(0.5, 0.8),
        joint_bounds={"shoulder": (-0.2, 0.6), "elbow": (-1.0, 0.1)},
    )
    np.testing.assert_array_equal(trajectory.positions[0], [0.1, -0.2])
    np.testing.assert_allclose(trajectory.positions[-1], seed, atol=1e-6)


def test_task_bounds_and_scaled_derivatives(solver):
    bounds = {"shoulder": (-0.2, 0.6), "elbow": (-1.0, 0.1)}
    trajectory = solver.plan(
        "arm",
        {"shoulder": 0.1, "elbow": -0.2},
        {"elbow": -0.7, "shoulder": 0.4},
        limits=MotionLimits(10.0, 0.8),
        joint_bounds=bounds,
        velocity_scale=0.2,
        acceleration_scale=0.3,
    )
    low, high = trajectory.bounds()
    assert np.all(low >= [-0.2, -1.0]) and np.all(high <= [0.6, 0.1])
    assert np.max(np.abs(trajectory.bounds(1))) <= 0.2 + 1e-8
    assert np.max(np.abs(trajectory.bounds(2))) <= 0.24 + 1e-8
    assert solver.joint_limits == {"shoulder": (-2.5, 2.5), "elbow": (-2.5, 2.5)}


@pytest.mark.parametrize(
    "options",
    [
        {"joint_bounds": {"shoulder": (0.2, 0.3)}},
        {"joint_bounds": {"shoulder": (-0.2, 0.3)}},
        {"joint_bounds": {"missing": (-1.0, 1.0)}},
        {"joint_bounds": {"shoulder": (float("nan"), 1.0)}},
        {"velocity_scale": 0.0},
        {"acceleration_scale": 2.0},
        {"seed": [0.1, 0.2]},
    ],
)
def test_invalid_point_to_point_requests(solver, options):
    with pytest.raises((ValueError, PlanningError)):
        solver.plan(
            "arm",
            {"shoulder": 0.1, "elbow": -0.2},
            [0.4, -0.7],
            limits=MotionLimits(0.5, 0.8),
            **options,
        )


def test_two_chains_share_timing_and_keep_public_names():
    import xml.etree.ElementTree as ET

    root = ET.Element("robot", name="two_arms")
    ET.SubElement(root, "link", name="world")
    chains = []
    for side in ("left", "right"):
        arm = ET.fromstring(MockEmbodiment().model.urdf)
        for element in arm.iter():
            for key in ("name", "link"):
                if key in element.attrib:
                    element.attrib[key] = side + "_" + element.attrib[key]
        root.extend(arm)
        mount = ET.SubElement(root, "joint", name=side + "_mount", type="fixed")
        ET.SubElement(mount, "parent", link="world")
        ET.SubElement(mount, "child", link=side + "_base")
        chains.append(
            Chain(
                side,
                side + "_base",
                side + "_tcp",
                (side + "_a", side + "_b"),
                (side + "_shoulder", side + "_elbow"),
            )
        )
    solver = Pyroki(Model(ET.tostring(root, encoding="unicode"), tuple(chains)))
    start = dict.fromkeys(solver.joint_limits, 0.0)
    goal = dict(zip(reversed(start), [0.1, -0.2, -0.7, 0.4]))
    trajectory = solver.plan(
        ("left", "right"), start, goal, limits=MotionLimits(0.5, 0.8)
    )
    assert trajectory.joints == ("left_a", "left_b", "right_a", "right_b")
    np.testing.assert_array_equal(trajectory.positions[-1], [0.4, -0.7, -0.2, 0.1])
    np.testing.assert_allclose(
        trajectory.sample(trajectory.duration / 2)[0], trajectory.positions[-1] / 2
    )
    for order, limit in [(1, 0.5), (2, 0.8)]:
        assert np.max(np.abs(trajectory.bounds(order))) <= limit + 1e-8
    for names in ((), ("left", "left")):
        with pytest.raises(ValueError):
            solver.plan(names, start, goal, limits=MotionLimits(0.5, 0.8))
    with pytest.raises(ValueError):
        solver.plan(("left", "right"), start, np.eye(4), limits=MotionLimits(0.5, 0.8))


@pytest.mark.parametrize(
    "variant", ["franka_wuji", "franka_sharpa", "franka_lsharpa_rg20"]
)
def test_packaged_franka_models_and_both_arms(variant):
    from importlib.resources import files
    import xml.etree.ElementTree as ET

    urdf = (
        files("lia_robots") / "resources" / "models" / variant / "robot.urdf"
    ).read_text()
    chains = tuple(
        Chain(
            side + "_arm",
            side + "_fr3v2_link0",
            side + "_fr3v2_link8",
            tuple(f"{side}_fr3v2_joint{i}" for i in range(1, 8)),
            tuple(f"{side}_fr3v2_joint{i}" for i in range(1, 8)),
        )
        for side in ("left", "right")
    )
    model = Model(urdf, chains)
    solver = Pyroki(model)
    start = {}
    for joint in ET.fromstring(urdf).findall("joint"):
        if joint.attrib["type"] != "fixed" and joint.find("mimic") is None:
            limit = joint.find("limit")
            start[joint.attrib["name"]] = float(
                np.clip(0, float(limit.attrib["lower"]), float(limit.attrib["upper"]))
            )
    seed = np.array([0, -0.3, 0, -1.5, 0, 1.2, 0.0])
    goal = np.array([0.2, -0.5, 0.3, -1.8, 0.2, 1.5, -0.2])
    for chain in chains:
        start.update(zip(chain.urdf_joints, seed))
    for chain in chains:
        pose = solver.fk(chain.name, goal)
        trajectory = solver.plan(chain.name, start, pose, limits=MotionLimits(0.5, 0.8))
        np.testing.assert_array_equal(trajectory.positions[0], seed)
        np.testing.assert_allclose(
            solver.fk(chain.name, trajectory.positions[-1]), pose, atol=2e-4
        )
        assert trajectory.model_digest == model.digest

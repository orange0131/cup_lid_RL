"""Opt-in native MoveIt planning in an isolated dual-arm model; no controllers or devices."""

import os
from pathlib import Path
import subprocess
import uuid
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

pytestmark = pytest.mark.skipif(
    os.environ.get("LIA_MOVEIT_NATIVE") != "1", reason="opt-in native move_group"
)


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    from ament_index_python.packages import get_package_prefix
    from importlib.resources import files
    from lia_robots.core.embodiment import Chain, Model
    from lia_robots.core.ros import Ros
    from lia_robots.planning._model import RobotModel
    from lia_robots.planning.moveit import MoveIt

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
    xml = (files("lia_robots") / "resources/models/franka_wuji/robot.urdf").read_text()
    parsed = RobotModel(Model(xml, chains))
    root = ET.Element("robot", name="dual_test")
    ET.SubElement(root, "link", name="world")
    for index, chain in enumerate(chains):
        root.extend(ET.fromstring(parsed.chains[chain.name].urdf))
        joint = ET.SubElement(root, "joint", name=chain.name + "_mount", type="fixed")
        ET.SubElement(joint, "parent", link="world")
        ET.SubElement(joint, "child", link=chain.base)
        ET.SubElement(joint, "origin", xyz=f"0 {index * 2} 0")
    xml = ET.tostring(root, encoding="unicode")
    model = Model(xml, chains)
    semantic = '<robot name="dual_test">' + "".join(
        f'<group name="{c.name}"><chain base_link="{c.base}" tip_link="{c.tip}"/></group>'
        for c in chains
    )
    semantic += '<group name="both_arms"><group name="left_arm"/><group name="right_arm"/></group></robot>'
    namespace = "/motion_" + uuid.uuid4().hex[:8]
    params = {
        "robot_description": xml,
        "robot_description_semantic": semantic,
        "robot_description_kinematics": {
            c.name: {
                "kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
                "kinematics_solver_timeout": 0.2,
            }
            for c in chains
        },
        "robot_description_planning": {
            "joint_limits": {
                name: {
                    "has_velocity_limits": True,
                    "max_velocity": 1.0,
                    "has_acceleration_limits": True,
                    "max_acceleration": 2.0,
                    "has_deceleration_limits": True,
                    "max_deceleration": -2.0,
                }
                for c in chains
                for name in c.urdf_joints
            },
            "cartesian_limits": {
                "max_trans_vel": 0.2,
                "max_trans_acc": 0.4,
                "max_trans_dec": -0.4,
                "max_rot_vel": 0.5,
            },
        },
        "planning_pipelines": ["ompl", "pilz_industrial_motion_planner"],
        "default_planning_pipeline": "ompl",
        "ompl": {
            "planning_plugin": "ompl_interface/OMPLPlanner",
            "request_adapters": "default_planner_request_adapters/AddTimeOptimalParameterization",
            "planner_configs": {"RRTConnect": {"type": "geometric::RRTConnect"}},
            **{
                name: {"planner_configs": ["RRTConnect"]}
                for name in ("left_arm", "right_arm", "both_arms")
            },
        },
        "pilz_industrial_motion_planner": {
            "planning_plugin": "pilz_industrial_motion_planner/CommandPlanner",
            "request_adapters": "",
        },
        "allow_trajectory_execution": False,
        "publish_robot_description": True,
        "publish_robot_description_semantic": True,
    }
    folder = tmp_path_factory.mktemp("moveit_native")
    config = folder / "params.yaml"
    config.write_text(yaml.safe_dump({"/**": {"ros__parameters": params}}))
    executable = (
        Path(get_package_prefix("moveit_ros_move_group"))
        / "lib/moveit_ros_move_group/move_group"
    )
    with (folder / "move_group.log").open("w") as log:
        process = subprocess.Popen(
            [
                str(executable),
                "--ros-args",
                "--params-file",
                str(config),
                "-r",
                "__ns:=" + namespace,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with Ros("motion_smoke_" + uuid.uuid4().hex[:8]) as ros:
                solver = MoveIt(model, ros, namespace=namespace, timeout_s=15.0)
                q = np.array([0.0, -0.3, 0.0, -1.5, 0.0, 1.2, 0.0])
                start = {
                    name: value for c in chains for name, value in zip(c.urdf_joints, q)
                }
                yield solver, start, chains, ros
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def test_native_ompl_preserves_timing_and_seeded_pose(native):
    from lia_robots.planning.pyroki import Pyroki

    solver, start, chains, _ = native
    chain = chains[0]
    target = np.array([0.2, -0.5, 0.3, -1.8, 0.2, 1.5, -0.2])
    pose = solver.fk(chain.name, target)
    np.testing.assert_allclose(
        pose, Pyroki(solver.model).fk(chain.name, target), atol=1e-6
    )
    trajectory = solver.plan(
        chain.name,
        start,
        pose,
        seed=dict(zip(chain.urdf_joints, target)),
        planner="RRTConnect",
        joint_bounds={chain.urdf_joints[-1]: (-0.5, 0.5)},
        velocity_scale=0.2,
        acceleration_scale=0.2,
        ik_timeout_s=0.5,
    )
    np.testing.assert_array_equal(
        trajectory.positions[0], [start[name] for name in chain.urdf_joints]
    )
    np.testing.assert_allclose(
        solver.fk(chain.name, trajectory.positions[-1]), pose, atol=1e-4
    )
    assert (
        trajectory.duration > 0
        and trajectory.velocities is not None
        and trajectory.accelerations is not None
    )
    assert np.any(abs(trajectory.velocities[1:-1]) > 1e-5)
    assert trajectory.bounds()[0][-1] >= -0.5 and trajectory.bounds()[1][-1] <= 0.5


def test_native_pilz_lin_follows_cartesian_line(native):
    solver, start, chains, _ = native
    chain = chains[0]
    initial = solver.fk(chain.name, [start[name] for name in chain.urdf_joints])
    target = initial.copy()
    target[2, 3] += 0.01
    trajectory = solver.plan(
        chain.name,
        start,
        target,
        pipeline="pilz_industrial_motion_planner",
        planner="LIN",
        velocity_scale=0.2,
        acceleration_scale=0.2,
    )
    assert (
        trajectory.duration > 0
        and trajectory.velocities is not None
        and trajectory.accelerations is not None
    )
    for time in np.linspace(0.0, trajectory.duration, 11):
        pose = solver.fk(chain.name, trajectory.sample(time)[0])
        np.testing.assert_allclose(pose[:2, 3], initial[:2, 3], atol=2e-4)
        np.testing.assert_allclose(pose[:3, :3], initial[:3, :3], atol=2e-4)
        assert initial[2, 3] - 2e-4 <= pose[2, 3] <= target[2, 3] + 2e-4
    np.testing.assert_allclose(
        solver.fk(chain.name, trajectory.positions[-1]), target, atol=1e-4
    )


def test_native_combined_group_plans_both_arms(native):
    solver, start, chains, _ = native
    target = dict(start)
    target[chains[0].urdf_joints[0]] += 0.1
    target[chains[1].urdf_joints[0]] -= 0.1
    trajectory = solver.plan(
        "both_arms",
        start,
        target,
        planner="RRTConnect",
        velocity_scale=0.1,
        acceleration_scale=0.1,
    )
    assert trajectory.joints == tuple(name for c in chains for name in c.joints)
    np.testing.assert_allclose(
        trajectory.positions[-1],
        [target[name] for name in trajectory.joints],
        atol=1e-5,
    )
    assert trajectory.duration > 0


def test_native_planning_keeps_attached_tool_collision(native):
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
    from moveit_msgs.srv import ApplyPlanningScene
    from shape_msgs.msg import SolidPrimitive
    from std_msgs.msg import Header
    from lia_robots.core.motion import PlanningError

    solver, start, chains, ros = native
    chain = chains[0]
    position = solver._fk_pose(start, chain.tip, "world")[:3, 3]
    obstacle_pose = Pose()
    obstacle_pose.position.x, obstacle_pose.position.y, obstacle_pose.position.z = (
        position.tolist()
    )
    obstacle_pose.orientation.w = 1.0
    tool_pose = Pose()
    tool_pose.orientation.w = 1.0
    obstacle = CollisionObject(
        id="test_obstacle",
        header=Header(frame_id="world"),
        primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.05])],
        primitive_poses=[obstacle_pose],
        operation=CollisionObject.ADD,
    )
    tool = AttachedCollisionObject(
        link_name=chain.tip,
        object=CollisionObject(
            id="test_tool",
            header=Header(frame_id=chain.tip),
            primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.05])],
            primitive_poses=[tool_pose],
            operation=CollisionObject.ADD,
        ),
    )
    service = ros.node.create_client(
        ApplyPlanningScene,
        solver._plan.srv_name.rsplit("/", 1)[0] + "/apply_planning_scene",
    )
    scene = PlanningScene(is_diff=True)
    scene.robot_state.is_diff = True
    scene.world.collision_objects = [obstacle]
    scene.robot_state.attached_collision_objects = [tool]
    try:
        assert solver._call(service, ApplyPlanningScene.Request(scene=scene)).success
        target = np.array([start[name] for name in chain.urdf_joints])
        target[0] += 0.01
        with pytest.raises(PlanningError):
            solver.plan(
                chain.name, start, target, planner="RRTConnect", planning_time_s=0.2
            )
        pose = solver.fk(chain.name, target)
        with pytest.raises(PlanningError):
            solver.plan(
                chain.name,
                start,
                pose,
                seed=dict(zip(chain.urdf_joints, target)),
                planner="RRTConnect",
                planning_time_s=0.2,
                ik_timeout_s=0.1,
            )
    finally:
        scene.world.collision_objects = [
            CollisionObject(id="test_obstacle", operation=CollisionObject.REMOVE)
        ]
        scene.robot_state.attached_collision_objects = [
            AttachedCollisionObject(
                link_name=chain.tip,
                object=CollisionObject(
                    id="test_tool", operation=CollisionObject.REMOVE
                ),
            )
        ]
        solver._call(service, ApplyPlanningScene.Request(scene=scene))
        ros.node.destroy_client(service)

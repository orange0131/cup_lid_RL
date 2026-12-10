import time
import uuid

import numpy as np
import pytest

pytest.importorskip("rclpy")
pytest.importorskip("moveit_msgs")

from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import CollisionObject
from moveit_msgs.srv import (
    GetPositionFK,
    GetPositionIK,
    GetMotionPlan,
    GetPlanningScene,
)
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration

from lia_robots.core.kinematics import IKError
from lia_robots.core.embodiment import Chain, Model
from lia_robots.core.motion import MotionLimits, PlanningError
from lia_robots.core.ros import Ros
from lia_robots.planning.moveit import MoveIt
from lia_robots.robots.mock import MockEmbodiment


class Services:
    def __init__(self, ros, model, prefix):
        self.ros, self.model, self.prefix = ros, model, prefix
        self.fault = False
        self.obstacle = False
        self.bad_frame = False
        self.bad_path = False
        self.delay = 0
        self.calls = []
        self.bad_time = False
        self.overshoot = False
        self.extra_joint = None
        self.duration = 12
        ros.node.declare_parameter("robot_description", model.urdf)
        groups = "".join(
            f'<group name="{c.name}"><chain base_link="{c.base}" tip_link="{c.tip}"/></group>'
            for c in model.chains
        )
        if len(model.chains) > 1:
            groups += (
                '<group name="both">'
                + "".join(f'<group name="{c.name}"/>' for c in model.chains)
                + "</group>"
            )
        ros.node.declare_parameter(
            "robot_description_semantic",
            '<robot name="lia_mock">' + groups + "</robot>",
        )
        for kind, name, handler in (
            (GetPositionFK, "compute_fk", self.fk),
            (GetPositionIK, "compute_ik", self.ik),
            (GetMotionPlan, "plan_kinematic_path", self.plan),
            (GetPlanningScene, "get_planning_scene", self.scene),
        ):
            ros.node.create_service(kind, prefix + "/" + name, handler)

    def fk(self, req, res):
        time.sleep(self.delay)
        state = dict(
            zip(req.robot_state.joint_state.name, req.robot_state.joint_state.position)
        )
        a, b = state["shoulder"], state["elbow"]
        pose = PoseStamped()
        pose.header.frame_id = "wrong" if self.bad_frame else req.header.frame_id
        pose.pose.position.x = 0.3 * np.cos(a) + 0.25 * np.cos(a + b)
        pose.pose.position.y = 0.3 * np.sin(a) + 0.25 * np.sin(a + b)
        pose.pose.orientation.z = np.sin((a + b) / 2)
        pose.pose.orientation.w = np.cos((a + b) / 2)
        res.pose_stamped, res.fk_link_names = [pose], ["tcp"]
        res.error_code.val = 1
        return res

    def ik(self, req, res):
        self.calls.append(req)
        res.error_code.val = -31 if self.fault else 1
        res.solution.joint_state = JointState(
            name=["elbow", "shoulder"], position=[-0.7, 0.4]
        )
        return res

    def scene(self, req, res):
        res.scene.world.collision_objects = (
            [CollisionObject(id="table")] if self.obstacle else []
        )
        return res

    def plan(self, req, res):
        self.calls.append(req)
        response = res.motion_plan_response
        response.error_code.val = -1 if self.fault else 1
        response.group_name = req.motion_plan_request.group_name
        response.trajectory_start = req.motion_plan_request.start_state
        start = dict(
            zip(
                req.motion_plan_request.start_state.joint_state.name,
                req.motion_plan_request.start_state.joint_state.position,
            )
        )
        target = {
            c.joint_name: c.position
            for c in req.motion_plan_request.goal_constraints[0].joint_constraints
        }
        if not target:
            target = {"shoulder": 0.4, "elbow": -0.7}
        names = list(reversed(target))
        if self.extra_joint:
            names.append(self.extra_joint)
        response.trajectory.joint_trajectory.joint_names = names
        response.trajectory.joint_trajectory.points = [
            JointTrajectoryPoint(
                positions=[start[n] + (0.2 if self.bad_path else 0.0) for n in names],
                velocities=[0.0] * len(names),
                accelerations=[0.0] * len(names),
            ),
            JointTrajectoryPoint(
                positions=[target.get(n, start[n] + 0.1) for n in names],
                velocities=[0.0] * len(names),
                accelerations=[0.0] * len(names),
                time_from_start=Duration(sec=0 if self.bad_time else self.duration),
            ),
        ]
        if self.overshoot:
            response.trajectory.joint_trajectory.points[0].velocities = [3.0, 0.0]
        self.last_response = response
        return res


@pytest.fixture
def backend():
    prefix = "/test_" + uuid.uuid4().hex[:8]
    model = MockEmbodiment().model
    with Ros(prefix[1:] + "_server") as server, Ros(prefix[1:] + "_client") as client:
        services = Services(server, model, prefix)
        solver = MoveIt(
            model,
            client,
            namespace=prefix,
            move_group=server.node.get_fully_qualified_name(),
            timeout_s=2.0,
        )
        yield solver, services


def test_fk_ik_and_native_plan(backend):
    solver, services = backend
    target = solver.fk("arm", [0.4, -0.7])
    np.testing.assert_allclose(solver.ik("arm", target, [0.1, -0.2]), [0.4, -0.7])
    req = services.calls[-1].ik_request
    assert req.group_name == "arm" and req.ik_link_name == "tcp"
    assert not req.avoid_collisions
    trajectory = solver.plan(
        "arm",
        {"shoulder": 0.1, "elbow": -0.2},
        [0.4, -0.7],
        limits=MotionLimits(0.5, 0.8),
    )
    np.testing.assert_allclose(trajectory.positions, [[0.1, -0.2], [0.4, -0.7]])
    assert services.calls[-1].motion_plan_request.start_state.is_diff
    assert trajectory.duration > 0


def test_model_mismatch_is_rejected_before_use(backend):
    import rclpy.parameter

    solver, services = backend
    services.ros.node.set_parameters(
        [rclpy.parameter.Parameter("robot_description", value='<robot name="wrong"/>')]
    )
    with pytest.raises(ValueError, match="model"):
        solver.fk("arm", [0.0, 0.0])


def test_errors_propagate_and_server_owns_collision_scene(backend):
    solver, services = backend
    target = solver.fk("arm", [0.4, -0.7])
    services.fault = True
    with pytest.raises(IKError):
        solver.ik("arm", target, [0.0, 0.0])
    with pytest.raises(PlanningError):
        solver.plan(
            "arm",
            {"shoulder": 0.0, "elbow": 0.0},
            [0.4, -0.7],
            limits=MotionLimits(1.0, 1.0),
        )
    services.fault, services.obstacle = False, True
    assert (
        solver.plan(
            "arm",
            {"shoulder": 0.0, "elbow": 0.0},
            [0.4, -0.7],
            limits=MotionLimits(1.0, 1.0),
        ).duration
        == 12.0
    )


def test_response_frames_and_start_are_checked(backend):
    solver, services = backend
    services.bad_frame = True
    with pytest.raises(RuntimeError, match="frame"):
        solver.fk("arm", [0.0, 0.0])
    services.bad_frame, services.bad_path = False, True
    with pytest.raises(PlanningError, match="start"):
        solver.plan(
            "arm",
            {"shoulder": 0.0, "elbow": 0.0},
            [0.4, -0.7],
            limits=MotionLimits(1.0, 1.0),
        )


def test_unknown_chain_is_rejected(backend):
    solver, _ = backend
    with pytest.raises(ValueError, match="chain"):
        solver.fk("missing", [0, 0])


def test_slow_service_has_wall_clock_timeout(backend):
    solver, services = backend
    solver.timeout_s = 0.1
    services.delay = 0.5
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        solver.fk("arm", [0.0, 0.0])
    assert time.monotonic() - started < 0.4


def test_native_timing_options_constraints_and_named_goal(backend):
    solver, services = backend
    trajectory = solver.plan(
        "arm",
        {"shoulder": 0.1, "elbow": -0.2},
        {"elbow": -0.7, "shoulder": 0.4},
        pipeline="ompl",
        planner="RRTConnect",
        joint_bounds={"elbow": (-1.0, 0.2)},
        velocity_scale=0.3,
        acceleration_scale=0.2,
        planning_time_s=1.5,
        attempts=3,
        joint_tolerance=0.01,
    )
    request = services.calls[-1].motion_plan_request
    assert (request.pipeline_id, request.planner_id) == ("ompl", "RRTConnect")
    assert request.allowed_planning_time == 1.5 and request.num_planning_attempts == 3
    assert (
        request.max_velocity_scaling_factor == 0.3
        and request.max_acceleration_scaling_factor == 0.2
    )
    (constraint,) = request.path_constraints.joint_constraints
    assert constraint.joint_name == "elbow"
    assert constraint.position - constraint.tolerance_below == pytest.approx(-1.0)
    assert constraint.position + constraint.tolerance_above == pytest.approx(0.2)
    np.testing.assert_array_equal(trajectory.times, [0.0, 12.0])
    np.testing.assert_array_equal(trajectory.velocities, np.zeros((2, 2)))
    assert trajectory.joints == ("shoulder", "elbow")


def test_seed_does_not_replace_measured_start(backend):
    solver, services = backend
    pose = solver.fk("arm", [0.4, -0.7])
    start = {"shoulder": 0.1, "elbow": -0.2}
    solver.plan(
        "arm",
        start,
        pose,
        seed={"shoulder": 0.3, "elbow": -0.6},
        reference_frame="base",
        target_frame="tcp",
        ik_timeout_s=0.2,
    )
    ik = next(call.ik_request for call in services.calls if hasattr(call, "ik_request"))
    assert dict(
        zip(ik.robot_state.joint_state.name, ik.robot_state.joint_state.position)
    ) == {"shoulder": 0.3, "elbow": -0.6}
    planned = services.calls[-1].motion_plan_request.start_state.joint_state
    assert dict(zip(planned.name, planned.position)) == start
    assert ik.avoid_collisions
    assert ik.robot_state.is_diff


@pytest.mark.parametrize("fault", ["bad_time", "overshoot"])
def test_invalid_native_trajectory_is_rejected(backend, fault):
    solver, services = backend
    setattr(services, fault, True)
    with pytest.raises(PlanningError):
        solver.plan(
            "arm",
            {"shoulder": 0.1, "elbow": -0.2},
            [0.4, -0.7],
            joint_bounds={"elbow": (-1.0, 0.2)},
        )


def test_lin_sends_pose_directly_in_the_named_frame(backend):
    solver, services = backend
    pose = solver.fk("arm", [0.4, -0.7])
    trajectory = solver.plan(
        "arm",
        {"shoulder": 0.1, "elbow": -0.2},
        pose,
        pipeline="pilz_industrial_motion_planner",
        planner="LIN",
        reference_frame="base",
        target_frame="tcp",
        position_tolerance_m=0.005,
        orientation_tolerance_rad=0.05,
    )
    assert not any(hasattr(call, "ik_request") for call in services.calls)
    request = services.calls[-1].motion_plan_request
    assert (
        request.pipeline_id == "pilz_industrial_motion_planner"
        and request.planner_id == "LIN"
    )
    (goal,) = request.goal_constraints
    assert not goal.joint_constraints
    (position,) = goal.position_constraints
    assert (position.header.frame_id, position.link_name) == ("base", "tcp")
    np.testing.assert_allclose(
        position.constraint_region.primitives[0].dimensions, [0.005]
    )
    assert goal.orientation_constraints[0].absolute_z_axis_tolerance == 0.05
    assert trajectory.duration == 12.0


@pytest.fixture
def dual_backend():
    original = MockEmbodiment().model
    xml = original.urdf.replace(
        "</robot>",
        """
      <link name="other_tcp"/>
      <joint name="slide" type="prismatic">
        <parent link="base"/><child link="other_tcp"/><axis xyz="1 0 0"/>
        <limit lower="-1" upper="1" velocity="1" effort="1"/>
      </joint></robot>""",
    )
    model = Model(
        xml,
        (
            *original.chains,
            Chain("other", "base", "other_tcp", ("device_slide",), ("slide",)),
        ),
    )
    prefix = "/dual_" + uuid.uuid4().hex[:8]
    with Ros(prefix[1:] + "_server") as server, Ros(prefix[1:] + "_client") as client:
        services = Services(server, model, prefix)
        yield (
            MoveIt(
                model,
                client,
                namespace=prefix,
                move_group=server.node.get_fully_qualified_name(),
            ),
            services,
        )


def test_combined_group_plans_once_and_maps_returned_columns(dual_backend):
    solver, services = dual_backend
    start = {"shoulder": 0.1, "elbow": -0.2, "slide": 0.0}
    target = {"slide": 0.3, "elbow": -0.7, "shoulder": 0.4}
    trajectory = solver.plan("both", start, target, planner="RRTConnect")
    assert len(services.calls) == 1
    assert services.calls[0].motion_plan_request.group_name == "both"
    assert trajectory.joints == ("shoulder", "elbow", "device_slide")
    np.testing.assert_allclose(trajectory.positions[-1], [0.4, -0.7, 0.3])
    assert solver.joint_limits["slide"] == (-1.0, 1.0)


def test_nonactive_joint_motion_is_rejected(dual_backend):
    solver, services = dual_backend
    services.extra_joint = "slide"
    with pytest.raises(PlanningError, match="outside"):
        solver.plan("arm", {"shoulder": 0.1, "elbow": -0.2, "slide": 0.0}, [0.4, -0.7])


@pytest.mark.parametrize("limits", [None, MotionLimits(10.0, 10.0)])
def test_model_velocity_limit_applies_between_native_samples(backend, limits):
    solver, services = backend
    services.duration = 1
    with pytest.raises(PlanningError, match="velocity"):
        solver.plan("arm", {"shoulder": 0.0, "elbow": 0.0}, [1.0, 0.0], limits=limits)

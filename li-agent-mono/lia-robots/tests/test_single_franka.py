from pathlib import Path
import time
import uuid
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from inspect_robots.errors import EmbodimentFault
from inspect_robots.scene import Scene
from inspect_robots.types import Action

from lia_robots.core.ros import Ros, image_message
from lia_robots.robots.franka_single import (
    FrankaObservationSource,
    ObservationNotReady,
    config,
    franka_single,
)


def options():
    prefix = "/single_test_" + uuid.uuid4().hex[:8]
    return dict(
        robot_id="test",
        device_id=prefix,
        startup_timeout_s=2.0,
        hold_timeout_s=0.15,
        left_arm={"state_topic": prefix + "/state", "action": prefix + "/jtc"},
        cameras={
            "cam0": {"topic": prefix + "/cam0", "height": 10, "width": 16},
            "cam1": {"topic": prefix + "/cam1", "height": 6, "width": 8},
        },
    )


def timed_plan(body, q, *, duration=1.0, delta=0.01):
    from lia_robots.core.motion import Trajectory

    return Trajectory(
        tuple(body.info.action_space.semantics.dim_labels),
        np.array([0.0, duration / 2, duration]),
        np.array([q, q + delta / 2, q + delta]),
        body.model.digest,
    )


def wait_trajectory(body, session):
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        status = body.trajectory_status(session)
        if status.phase != "submitted":
            return status
        body.renew_control_lease(session)
        time.sleep(0.005)
    raise AssertionError("goal acknowledgement did not arrive")


def test_timed_trajectory_preserves_knots_and_expiry_invalidates_session(
    tmp_path, monkeypatch
):
    from inspect_robots.errors import SafetyAbort

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    opts = options()
    fake = FakeArm(config(**opts))
    body = franka_single(**opts)
    try:
        sample = body.reset(Scene("test", "hold"))
        session = body.begin_trajectory_control()
        plan = timed_plan(body, sample.state["joint_pos"])
        receipt = body.submit_trajectory(session, plan, start_delay_s=0.02)
        assert receipt.phase == "submitted"
        status = wait_trajectory(body, session)
        assert status.phase in ("accepted", "succeeded")
        assert status.submission_id == receipt.submission_id
        assert status.accepted_at_s is not None
        deadline = time.monotonic() + 1.0
        while not any(len(goal.points) == 3 for goal in fake.goals):
            assert time.monotonic() < deadline
            time.sleep(0.005)
        sent = next(goal for goal in fake.goals if len(goal.points) == 3)
        np.testing.assert_allclose([p.positions for p in sent.points], plan.positions)
        np.testing.assert_allclose(
            [
                p.time_from_start.sec + p.time_from_start.nanosec / 1e9
                for p in sent.points
            ],
            [0.02, 0.52, 1.02],
        )
        with pytest.raises(SafetyAbort, match="timed trajectory"):
            body.step(Action(sample.state["joint_pos"]))
        with pytest.raises(SafetyAbort, match="timed trajectory"):
            body.route(None)
        count = len(fake.goals)
        for _ in range(5):
            time.sleep(0.05)
            body.renew_control_lease(session)
            body.get_observation()
        assert len(fake.goals) == count
        # Reading feedback must not keep autonomous execution alive.
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            try:
                body.get_observation()
            except EmbodimentFault:
                break
            time.sleep(0.02)
        with pytest.raises((SafetyAbort, EmbodimentFault)):
            body.renew_control_lease(session)
        with pytest.raises((SafetyAbort, EmbodimentFault)):
            body.submit_trajectory(session, plan, start_delay_s=0.02)
        body.stop()
        with pytest.raises(SafetyAbort):
            body.renew_control_lease(session)
        renewed = body.begin_trajectory_control()
        assert renewed != session
        assert body.trajectory_status(renewed) is None
        body.stop()
    finally:
        body.close()
        fake.close()


def test_timed_trajectory_rejects_speed_model_and_time_mismatches_without_dispatch(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    opts = options()
    fake = FakeArm(config(**opts))
    body = franka_single(**opts)
    try:
        sample = body.reset(Scene("test", "hold"))
        session = body.begin_trajectory_control()
        plan = timed_plan(body, sample.state["joint_pos"])
        count = len(fake.goals)
        with pytest.raises(ValueError, match="max_velocity"):
            body.submit_trajectory(
                session,
                timed_plan(body, sample.state["joint_pos"], duration=0.01),
                start_delay_s=0.02,
            )
        with pytest.raises(ValueError, match="model"):
            body.submit_trajectory(
                session, replace(plan, model_digest="other"), start_delay_s=0.02
            )
        with pytest.raises(ValueError, match="nanosecond"):
            body.submit_trajectory(
                session,
                replace(plan, times=np.array([0.0, 1e-12, 1e-11])),
                start_delay_s=0.02,
            )
        assert len(fake.goals) == count
        body.stop()
    finally:
        body.close()
        fake.close()


def test_delayed_superseded_acceptance_cannot_replace_current_status():
    from concurrent.futures import Future
    from types import SimpleNamespace as NS

    from lia_robots.core.trajectory_execution import TrajectoryStatus
    from lia_robots.robots.devices import fr3v2
    from lia_robots.robots.parts import TrajectoryArm

    arm = TrajectoryArm("left_arm", fr3v2("left"), "/state", "/action", 0.5)
    faults, cancelled = [], []
    arm._fault = faults.append
    older, latest = Future(), Future()
    result = Future()
    result.set_result(NS(status=5))
    handle = NS(
        accepted=True,
        cancel_goal_async=lambda: cancelled.append("old"),
        get_result_async=lambda: result,
    )
    older.set_result(handle)
    arm._latest = latest
    arm._latest_status = TrajectoryStatus("new", "submitted", 10.0)
    arm._on_goal(older)
    assert cancelled == ["old"]
    assert arm.trajectory_status().submission_id == "new"
    assert not faults


def test_lost_result_reports_unknown_instead_of_completed_failure():
    from concurrent.futures import Future

    from lia_robots.core.trajectory_execution import TrajectoryStatus
    from lia_robots.robots.devices import fr3v2
    from lia_robots.robots.parts import TrajectoryArm

    arm = TrajectoryArm("left_arm", fr3v2("left"), "/state", "/action", 0.5)
    request, result = Future(), Future()
    result.set_exception(ConnectionError("result lost"))
    arm._latest = request
    arm._pending_goals[request] = result
    arm._latest_status = TrajectoryStatus("test", "accepted", 10.0, 10.01)
    faults = []
    arm._fault = faults.append
    arm._on_result(request, result)
    assert arm.trajectory_status().phase == "unknown"
    assert request in arm._pending_goals
    assert faults == ["result lost"]


def test_stop_waits_for_late_acceptance_then_issues_a_fresh_hold(monkeypatch):
    from concurrent.futures import Future
    import threading
    from types import SimpleNamespace as NS

    from lia_robots.robots.devices import fr3v2
    from lia_robots.robots.parts import Joints, TrajectoryArm

    def completed(value):
        future = Future()
        future.set_result(value)
        return future

    events = []
    old_goal, old_result = Future(), Future()
    hold_result = completed(NS(status=4, result=NS(error_code=0)))
    holding = NS(accepted=True, get_result_async=lambda: hold_result)
    arm = TrajectoryArm("left_arm", fr3v2("left"), "/state", "/action", 0.5)
    arm._latest = completed(holding)
    arm._pending_goals = {old_goal: None, arm._latest: hold_result}

    def cancel():
        events.append("cancel_old")
        old_result.set_result(NS(status=5))
        return completed(None)

    def hold():
        events.append("final_hold")
        arm._latest = completed(holding)

    monkeypatch.setattr(arm, "hold", hold)
    monkeypatch.setattr(
        Joints, "confirm_hold", lambda *args: events.append("confirmed")
    )
    thread = threading.Thread(
        target=lambda: (
            time.sleep(0.02),
            old_goal.set_result(
                NS(
                    accepted=True,
                    get_result_async=lambda: old_result,
                    cancel_goal_async=cancel,
                )
            ),
        )
    )
    thread.start()
    try:
        arm.confirm_hold(1, time.monotonic() + 1)
    finally:
        thread.join()
    assert events == ["cancel_old", "final_hold", "confirmed"]


@pytest.mark.parametrize("failure,phase", [("reject", "rejected"), ("abort", "failed")])
def test_timed_ros_goal_failure_is_reported_and_latches_fault(
    tmp_path, monkeypatch, failure, phase
):
    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    opts = options()
    fake = FakeArm(config(**opts))
    body = franka_single(**opts)
    try:
        sample = body.reset(Scene("test", "hold"))
        session = body.begin_trajectory_control()
        setattr(fake, failure, True)
        body.submit_trajectory(
            session, timed_plan(body, sample.state["joint_pos"]), start_delay_s=0.02
        )
        deadline = time.monotonic() + 1.0
        while body.trajectory_status(session).phase != phase:
            assert time.monotonic() < deadline
            time.sleep(0.005)
        with pytest.raises(EmbodimentFault):
            body.renew_control_lease(session)
        setattr(fake, failure, False)
        body.stop()
    finally:
        fake.reject = fake.abort = False
        body.close()
        fake.close()


def test_close_confirms_hold_for_active_timed_session(tmp_path, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    opts = options()
    fake = FakeArm(config(**opts))
    body = franka_single(**opts)
    try:
        sample = body.reset(Scene("test", "hold"))
        session = body.begin_trajectory_control()
        body.submit_trajectory(
            session, timed_plan(body, sample.state["joint_pos"]), start_delay_s=0.02
        )
        wait_trajectory(body, session)
        body.close()
        assert len(fake.goals[-1].points) == 1
        assert all(v == 0 for v in fake.goals[-1].points[0].velocities)
        assert body._trajectory_session is None and body._ros is None
    finally:
        body.close()
        fake.close()


def test_joint_only_body_resets_without_any_camera_frames(tmp_path, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    opts = options()
    fake = FakeArm(config(**opts))
    fake.cameras.clear()
    body = franka_single(**opts, with_cameras=False)
    try:
        sample = body.reset(Scene("home", "Return home"))
        assert sample.images == {}
        assert not body.info.observation_space.cameras
        assert sample.state["joint_pos"].shape == (7,)
        body.stop()
    finally:
        body.close()
        fake.close()


def test_single_model_is_exact_bare_fr3_subtree_with_no_fabricated_mount():
    body = franka_single(**options())
    try:
        root = ET.fromstring(body.model.urdf)
        assert {
            j.get("name") for j in root.findall("joint") if j.get("type") != "fixed"
        } == {f"left_fr3v2_joint{i}" for i in range(1, 8)}
        assert len(root.findall("link")) == 9
        assert all(
            "right" not in l.get("name") and "hand" not in l.get("name")
            for l in root.findall("link")
        )
        assert body.model.chains[0].base == "left_fr3v2_link0"
        assert body.model.chains[0].tip == "left_fr3v2_link8"
        assert body.model.resources
        joints = body.info.action_space.semantics.dim_labels
        assert body.model.state(dict(zip(joints, range(7)))) == dict(
            zip(joints, range(7))
        )
    finally:
        body.close()


def test_real_control_requires_device_identity():
    with pytest.raises(ValueError, match="device_id"):
        franka_single(robot_id="test")


def test_completion_tolerances_map_model_order_and_scale_into_ros_goal(
    tmp_path, monkeypatch
):
    from dataclasses import replace
    from lia_robots.core.motion import Trajectory
    from lia_robots.core.trajectory_execution import TrajectoryCompletion

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    opts = options()
    fake = FakeArm(config(**opts))
    body = franka_single(**opts)
    coordinates = body.model.state_coordinates
    body.model = replace(
        body.model,
        coordinates=(replace(coordinates[0], scale=-2.0), *coordinates[1:]),
    )
    try:
        q = body.reset(Scene("test", "completion")).state["joint_pos"]
        names = tuple(c.model_joint for c in body.model.state_coordinates)
        positions = body.model.state(dict(zip(fake.names, q, strict=True)))
        row = np.array([positions[name] for name in reversed(names)])
        trajectory = Trajectory(
            names[::-1], [0.0, 0.1, 0.2], [row] * 3, body.model.digest
        )
        completion = TrajectoryCompletion(
            tuple(np.linspace(0.01, 0.02, 7)), (0.02,) * 7, 30.25
        )
        session = body.begin_trajectory_control()
        with pytest.raises(ValueError, match="every trajectory joint"):
            body.submit_trajectory(
                session,
                trajectory,
                start_delay_s=0.02,
                completion=TrajectoryCompletion((0.02,) * 6, (0.02,) * 6, 30.0),
            )
        assert not any(len(g.trajectory.points) == 3 for g in fake.goal_requests)
        body.submit_trajectory(
            session, trajectory, start_delay_s=0.02, completion=completion
        )
        deadline = time.monotonic() + 1
        while not any(len(g.trajectory.points) == 3 for g in fake.goal_requests):
            assert time.monotonic() < deadline
            body.renew_control_lease(session)
            time.sleep(0.005)
        sent = next(g for g in fake.goal_requests if len(g.trajectory.points) == 3)
        assert [t.name for t in sent.goal_tolerance] == fake.names
        np.testing.assert_allclose(
            [t.position for t in sent.goal_tolerance],
            np.asarray(completion.position_tolerance)[::-1] / [2, 1, 1, 1, 1, 1, 1],
        )
        np.testing.assert_allclose(
            [t.velocity for t in sent.goal_tolerance], [0.01, *([0.02] * 6)]
        )
        assert sent.goal_time_tolerance.sec == 30
        assert sent.goal_time_tolerance.nanosec == 250_000_000
        body.stop()
    finally:
        body.close()
        fake.close()


class FakeArm:
    def __init__(self, cfg):
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionServer
        from rclpy.callback_groups import ReentrantCallbackGroup
        from sensor_msgs.msg import JointState, Image

        self.cfg = cfg
        self.ros = Ros("single_fake_" + uuid.uuid4().hex[:8])
        self.q = np.array([0.0, 0.5, -0.5, -1.5, -1.0, 2.5, 1.5])
        self.names = [f"left_fr3v2_joint{i}" for i in range(1, 8)]
        self.goals = []
        self.goal_requests = []
        self.publishing = True
        self.reject = self.abort = False
        self.state = self.ros.node.create_publisher(
            JointState, cfg.left_arm.state_topic, 10
        )
        self.cameras = {
            key: self.ros.node.create_publisher(Image, c.topic, 10)
            for key, c in cfg.cameras.items()
        }
        self.server = ActionServer(
            self.ros.node,
            FollowJointTrajectory,
            cfg.left_arm.action,
            self.execute,
            goal_callback=self.goal,
            callback_group=ReentrantCallbackGroup(),
        )
        self.ros.node.create_timer(
            0.02, self.publish, callback_group=ReentrantCallbackGroup()
        )

    def goal(self, request):
        from rclpy.action import GoalResponse

        return GoalResponse.REJECT if self.reject else GoalResponse.ACCEPT

    def execute(self, handle):
        from control_msgs.action import FollowJointTrajectory

        trajectory = handle.request.trajectory
        self.goal_requests.append(handle.request)
        self.goals.append(trajectory)
        if self.abort:
            handle.abort()
            return FollowJointTrajectory.Result(error_code=-1)
        target = dict(zip(trajectory.joint_names, trajectory.points[-1].positions))
        self.q = np.array([target[n] for n in self.names])
        handle.succeed()
        return FollowJointTrajectory.Result()

    def publish(self):
        from sensor_msgs.msg import JointState

        if not self.publishing:
            return
        stamp = self.ros.node.get_clock().now().to_msg()
        message = JointState(name=self.names[::-1], position=self.q[::-1].tolist())
        message.header.stamp = stamp
        self.state.publish(message)
        for key, publisher in self.cameras.items():
            camera = self.cfg.cameras[key]
            pixels = np.full((camera.height, camera.width, 3), 83, dtype=np.uint8)
            publisher.publish(
                image_message(
                    pixels,
                    encoding="rgb8",
                    stamp_ns=stamp.sec * 10**9 + stamp.nanosec,
                    frame=key,
                )
            )

    def close(self):
        self.ros.close()


def test_readonly_observation_never_submits_a_goal():
    cfg = config(**options())
    fake = FakeArm(cfg)
    try:
        with FrankaObservationSource(cfg, "observe") as source:
            deadline = time.monotonic() + 3.0
            while True:
                try:
                    sample = source.get_observation()
                    break
                except ObservationNotReady:
                    assert time.monotonic() < deadline
                    time.sleep(0.02)
            np.testing.assert_array_equal(sample.state["joint_pos"], fake.q)
            assert sample.images["cam0"].shape == (10, 16, 3)
            assert sample.state_time > 0 and sample.image_times["cam1"] > 0
            assert fake.goals == []
    finally:
        fake.close()


def test_framework_step_watchdog_and_confirmed_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    opts = options()
    fake = FakeArm(config(**opts))
    body = franka_single(**opts)
    try:
        sample = body.reset(Scene("test", "hold"))
        target = sample.state["joint_pos"] + 0.001
        body.step(Action(target))
        time.sleep(0.3)
        with pytest.raises(EmbodimentFault, match="hold timeout"):
            body.step(Action(target))
        body.stop()
        body.step(Action(target))
        body.stop()
        assert fake.goals
        assert all(
            len(goal.points) == 1 and len(goal.joint_names) == 7 for goal in fake.goals
        )
    finally:
        body.close()
        fake.close()


def test_scheduled_trajectory_sends_fixed_ros_origin_and_rejects_late_or_displaced_start(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    opts = options()
    fake = FakeArm(config(**opts))
    body = franka_single(**opts)
    try:
        sample = body.reset(Scene("test", "hold"))
        session = body.begin_trajectory_control()
        plan = timed_plan(body, sample.state["joint_pos"], delta=0.0)
        plan = replace(plan, velocities=np.zeros_like(plan.positions))
        origin = time.monotonic()
        expected_ros_origin = body.clock.now_ns()
        body.submit_trajectory(session, plan, start_delay_s=0.0, start_at_s=origin)
        wait_trajectory(body, session)
        sent = next(goal for goal in fake.goals if len(goal.points) == 3)
        stamp = sent.header.stamp.sec * 10**9 + sent.header.stamp.nanosec
        assert abs(stamp - expected_ros_origin) < 2_000_000
        assert (
            sent.points[0].time_from_start.sec
            == sent.points[0].time_from_start.nanosec
            == 0
        )
        np.testing.assert_allclose([p.velocities for p in sent.points], plan.velocities)
        count = len(fake.goals)
        with pytest.raises(ValueError, match="submission window"):
            body.submit_trajectory(
                session, plan, start_delay_s=0.0, start_at_s=time.monotonic() - 0.1
            )
        with pytest.raises(ValueError, match="diverges"):
            body.submit_trajectory(
                session,
                replace(plan, positions=plan.positions + 0.1),
                start_delay_s=0.0,
                start_at_s=time.monotonic(),
            )
        with pytest.raises(ValueError, match="finite"):
            body.submit_trajectory(
                session, plan, start_delay_s=0.0, start_at_s=float("nan")
            )
        assert len(fake.goals) == count
        body.stop()
    finally:
        body.close()
        fake.close()

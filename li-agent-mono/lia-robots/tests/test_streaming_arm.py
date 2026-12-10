import time
import uuid

import numpy as np
import pytest
from inspect_robots.scene import Scene
from inspect_robots.errors import SafetyAbort, EmbodimentFault
from lia_robots.core.motion import Trajectory
from lia_robots.robots.franka_single import franka_single
from test_gello_impedance import FakeStation, wait_applied


class StreamingStation(FakeStation):
    def __init__(self, namespace):
        super().__init__(namespace)
        from lia_interfaces.msg import ArmCommand, ArmControlState, ArmGoal
        from lia_interfaces.srv import SetArmHold

        self.stream = []
        self.joint_goals = []
        self.control_id = self.sequence = 0
        self.holding = True
        self.stream_feedback = True
        self.position_offset = np.zeros(7)
        self.hold_requests = []
        self.reject_hold = False
        self.was_active = False
        node = self.ros.node
        endpoint = namespace + "/left_streaming_controller"
        publisher = node.create_publisher(
            ArmControlState, endpoint + "/stream_state", 1
        )

        def active():
            enabled = self.states.get("left_streaming_controller") == "active"
            if enabled and not self.was_active:
                self.control_id = self.sequence = 0
                self.holding = True
            self.was_active = enabled
            return enabled

        def hold(request, response):
            response.accepted = (
                active()
                and not self.reject_hold
                and request.control_id >= self.control_id
            )
            self.hold_requests.append(request)
            if response.accepted:
                self.control_id = request.control_id
                self.sequence = 0
                self.holding = request.hold
            return response

        def command(message):
            if (
                active()
                and not self.holding
                and message.control_id == self.control_id
                and message.sequence > self.sequence
            ):
                self.stream.append((time.monotonic(), message))
                self.sequence = message.sequence
                self.reference = np.asarray(message.positions)
                self.q = self.reference + self.position_offset

        def goal(message):
            self.joint_goals.append(message)
            command(message.target)

        def publish():
            if not active() or not self.stream_feedback:
                return
            msg = ArmControlState(
                control_id=self.control_id,
                command_sequence=self.sequence,
                holding=self.holding,
                valid=True,
                joint_names=self.names,
                reference_position=self.reference.tolist(),
                reference_velocity=[0.0] * 7,
                position=self.q.tolist(),
                velocity=[0.0] * 7,
                effort=[0.0] * 7,
            )
            msg.header.stamp = node.get_clock().now().to_msg()
            publisher.publish(msg)

        node.create_service(SetArmHold, endpoint + "/set_hold", hold)
        node.create_subscription(ArmCommand, endpoint + "/stream_command", command, 1)
        self.goal_subscription = node.create_subscription(
            ArmGoal, endpoint + "/joint_goal", goal, 1
        )
        node.create_timer(0.005, publish)


def until(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.005)


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    bodies, stations = [], []

    def make(**backends):
        ns = "/streaming_test_" + uuid.uuid4().hex[:8]
        fake = StreamingStation(ns)
        stations.append(fake)
        body = franka_single(
            robot_id="test",
            device_id=ns,
            cameras={},
            startup_timeout_s=2.0,
            hold_timeout_s=0.5,
            left_arm={
                "state_topic": ns + "/state",
                "action": ns + "/left_arm_controller/follow_joint_trajectory",
                "max_velocity": 1.0,
            },
            **backends,
        )
        bodies.append(body)
        return body, fake

    yield make
    for body in bodies:
        body.close()
    for fake in stations:
        fake.close()


def plan(body, q, delta=0.01, duration=0.15):
    return Trajectory(
        tuple(body.model.state_coordinates[i].model_joint for i in range(7)),
        np.array([0.0, duration]),
        np.array([q, q + delta]),
        body.model.digest,
    )


def test_teleoperation_uses_streaming_and_acknowledged_hold(station):
    body, fake = station(
        control_mode="gello_impedance", teleop_backend="streaming_impedance"
    )
    q = body.reset(Scene("test", "streaming teleop")).state["joint_pos"]
    assert "timed_trajectory" not in body.info.capabilities
    body.submit_joint_target(q + 0.005)
    wait_applied(body)
    assert len(fake.stream) == 1 and not fake.commands
    first_id = fake.control_id
    body.submit_joint_target(q + 0.005, hold=True)
    wait_applied(body)
    assert fake.holding and fake.control_id > first_id
    count = len(fake.stream)
    time.sleep(0.22)
    assert len(fake.stream) == count
    body.submit_joint_target(q + 0.01)
    wait_applied(body)
    assert not fake.holding
    body.stop()
    body.close()
    assert fake.states["left_arm_controller"] == "active"


def test_bounded_goal_is_separate_from_per_period_position_stream(station):
    body, fake = station(
        control_mode="gello_impedance", teleop_backend="streaming_impedance"
    )
    q = body.reset(Scene("test", "bounded joint goal")).state["joint_pos"]
    with pytest.raises(ValueError, match="per-period"):
        body.submit_joint_target(q + 0.5)
    body.submit_joint_target(q + 0.5, velocity_limit=0.72)
    wait_applied(body)
    assert len(fake.joint_goals) == 1
    goal = fake.joint_goals[0]
    assert goal.velocity_limit == 0.72
    assert goal.target.control_id == fake.control_id
    np.testing.assert_allclose(goal.target.positions, q + 0.5)
    feedback = body.joint_target_feedback()
    np.testing.assert_allclose(feedback["reference_position"], q + 0.5)
    assert feedback["command_sequence"] == goal.target.sequence
    body.stop()


def test_old_controller_cannot_receive_unlimited_goal_as_legacy_position(station):
    body, fake = station(
        control_mode="gello_impedance", teleop_backend="streaming_impedance"
    )
    q = body.reset(Scene("test", "old controller")).state["joint_pos"]
    fake.ros.node.destroy_subscription(fake.goal_subscription)
    until(lambda: body._groups[0]._goal_publisher.get_subscription_count() == 0)
    with pytest.raises(RuntimeError, match="rebuilt controller"):
        body.submit_joint_target(q + 0.5, velocity_limit=0.72)
    assert not fake.stream and not fake.joint_goals
    body.stop()


def test_streaming_goal_limits_match_fr3v2_device_coordinates():
    from pathlib import Path
    import yaml
    from lia_robots.robots.devices import fr3v2

    config = yaml.safe_load(
        (
            Path(__file__).parents[2]
            / "ros2/src/lia_moveit/config/lia_fr3v2_ros_controllers.yaml"
        ).read_text()
    )["/**"]["left_streaming_controller"]["ros__parameters"]
    codec = fr3v2("left")
    np.testing.assert_allclose(
        config["goal_position_lower"], codec.lower, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        config["goal_position_upper"], codec.upper, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("velocity", [0.0, -0.1, 1.01, float("nan"), float("inf")])
def test_invalid_goal_velocity_cannot_be_submitted(station, velocity):
    body, fake = station(
        control_mode="gello_impedance", teleop_backend="streaming_impedance"
    )
    q = body.reset(Scene("test", "bad goal speed")).state["joint_pos"]
    with pytest.raises(ValueError, match="velocity limit"):
        body.submit_joint_target(q + 0.5, velocity_limit=velocity)
    assert not fake.stream and not fake.joint_goals
    body.stop()


def test_timed_sampling_preserves_origin_and_stop_fences_pending_plan(station):
    body, fake = station(arm_backend="streaming_impedance")
    q = body.reset(Scene("test", "streaming policy")).state["joint_pos"]
    session = body.begin_trajectory_control()
    trajectory = plan(body, q)
    submitted = body.submit_trajectory(session, trajectory, start_delay_s=0.04)
    with pytest.raises(SafetyAbort, match="timed trajectory"):
        body.submit_joint_target(q)
    until(lambda: body.trajectory_status(session).phase == "succeeded")
    status = body.trajectory_status(session)
    assert (
        status.submission_id == submitted.submission_id
        and status.accepted_at_s is not None
    )
    assert len(fake.stream) >= 5
    for stamp, message in fake.stream:
        elapsed = stamp - submitted.submitted_at_s - 0.04
        expected = trajectory.sample(elapsed)[0]
        np.testing.assert_allclose(message.positions, expected, atol=0.002)
    count = len(fake.stream)
    body.stop()
    time.sleep(0.05)
    count = len(fake.stream)
    time.sleep(0.05)
    assert len(fake.stream) == count and fake.holding
    with pytest.raises(SafetyAbort):
        body.submit_trajectory(session, trajectory, start_delay_s=0.02)


def test_timer_does_not_renew_body_control_lease(station):
    body, fake = station(arm_backend="streaming_impedance")
    q = body.reset(Scene("test", "lease")).state["joint_pos"]
    session = body.begin_trajectory_control()
    body.submit_trajectory(session, plan(body, q, duration=2), start_delay_s=0.02)
    until(lambda: fake.holding and bool(fake.stream))
    with pytest.raises(EmbodimentFault):
        body.get_observation()
    body.stop()


@pytest.mark.parametrize(
    "policy,teleop",
    [
        ("trajectory", "streaming_impedance"),
        ("streaming_impedance", "gello_impedance"),
        ("streaming_impedance", "streaming_impedance"),
    ],
)
def test_intervention_backends_preserve_ownership_and_invalidate_session(
    station, policy, teleop
):
    body, fake = station(
        control_mode="expo_intervention", arm_backend=policy, teleop_backend=teleop
    )
    q = body.reset(Scene("test", "handoff")).state["joint_pos"]
    session = body.begin_trajectory_control()
    body.submit_trajectory(session, plan(body, q, duration=1), start_delay_s=0.02)
    until(lambda: body.trajectory_status(session).phase in ("accepted", "succeeded"))
    body.request_control_mode("gello")
    with pytest.raises(SafetyAbort):
        body.submit_trajectory(session, plan(body, q), start_delay_s=0.02)
    until(body.control_mode_ready)
    q = body.get_observation().state["joint_pos"]
    if teleop == "gello_impedance":
        count = len(fake.stream)
        time.sleep(0.03)
        assert len(fake.stream) == count
    body.submit_joint_target(q + 0.005, hold=True)
    wait_applied(body)
    body.stop()

    body.request_control_mode("policy")
    until(body.control_mode_ready)
    renewed = body.begin_trajectory_control()
    assert renewed != session
    with pytest.raises(SafetyAbort):
        body.submit_joint_target(q)
    body.stop()
    body.reset(Scene("next", "reset"))
    expected = (
        "left_streaming_controller"
        if policy == "streaming_impedance"
        else "left_arm_controller"
    )
    assert fake.states[expected] == "active"
    body.close()
    assert fake.states["left_arm_controller"] == "active"


def test_scheduled_replacement_keeps_external_time_origin(station):
    body, fake = station(arm_backend="streaming_impedance")
    q = body.reset(Scene("test", "scheduled replacement")).state["joint_pos"]
    session = body.begin_trajectory_control()
    first = body.submit_trajectory(
        session, plan(body, q, duration=1), start_delay_s=0.02
    )
    until(lambda: body.trajectory_status(session).phase == "accepted")
    q = body.get_observation().state["joint_pos"]
    origin = time.monotonic() - 0.01
    trajectory = plan(body, q, delta=-0.01, duration=0.15)
    second = body.submit_trajectory(
        session, trajectory, start_delay_s=0, start_at_s=origin
    )
    assert second.submission_id != first.submission_id
    until(lambda: body.trajectory_status(session).phase == "succeeded")
    np.testing.assert_allclose(fake.q, q - 0.01, atol=1e-6)
    body.stop()


def test_missing_feedback_stops_sampler_and_fails_trajectory(station):
    body, fake = station(arm_backend="streaming_impedance")
    q = body.reset(Scene("test", "feedback loss")).state["joint_pos"]
    session = body.begin_trajectory_control()
    body.submit_trajectory(session, plan(body, q, duration=2), start_delay_s=0.02)
    until(lambda: bool(fake.stream))
    fake.stream_feedback = False
    until(lambda: body._groups[0].trajectory_status().phase == "failed")
    count = len(fake.stream)
    time.sleep(0.04)
    assert len(fake.stream) == count
    fake.stream_feedback = True
    body.stop()


def test_scheduled_replacement_uses_active_reference_and_still_rejects_jumps(station):
    body, fake = station(arm_backend="streaming_impedance", control_hz=30.0)
    q = body.reset(Scene("test", "tracking lag")).state["joint_pos"]
    session = body.begin_trajectory_control()
    trajectory = plan(body, q, delta=0.0, duration=1.0)
    body.submit_trajectory(session, trajectory, start_delay_s=0.02)
    until(lambda: body.trajectory_status(session).phase == "accepted")
    fake.position_offset[-1] = -0.0493
    until(lambda: abs(body.get_observation().state["joint_pos"][-1] - q[-1]) > 0.04)
    replacement = body.submit_trajectory(
        session, trajectory, start_delay_s=0.0, start_at_s=time.monotonic()
    )
    until(lambda: body.trajectory_status(session).phase == "accepted")
    assert body.trajectory_status(session).submission_id == replacement.submission_id
    with pytest.raises(ValueError, match="diverges"):
        body.submit_trajectory(
            session,
            plan(body, q + 0.06, delta=0.0, duration=1.0),
            start_delay_s=0.0,
            start_at_s=time.monotonic(),
        )
    assert body.trajectory_status(session).submission_id == replacement.submission_id
    body.stop()


def test_missing_next_chunk_executes_rolling_guard_and_stays_at_rest(station):
    from lia_policies.pi05_single_franka.protocol import SingleFrankaConfig
    from lia_policies.pi05_single_franka.rtc import RtcController
    from lia_workbench.experiments.pi05_single_franka import _model_trajectory

    body, fake = station(arm_backend="streaming_impedance")
    fake.q = np.array([0.0, 0.5, -0.5, -1.5, -1.0, 2.5, 1.5])
    fake.reference = fake.q.copy()
    q = body.reset(Scene("test", "fallback braking")).state["joint_pos"]
    session = body.begin_trajectory_control()
    cfg = SingleFrankaConfig(
        "test", execute_steps=8, handoff_blend_steps=4, lead_time_s=0.05
    )
    now = time.monotonic()
    scheduler = RtcController(
        cfg, body.info.action_space, started_at=now, align_source_time=True
    )
    receipt = dict(
        inference_id="first",
        source_state_time_s=now - 0.05,
        source_image_times_s={"cam0": now - 0.05},
    )
    actions = q + np.arange(1, 51)[:, None] / 20 * 0.02
    prepared, rejection = scheduler.prepare((actions, receipt, now - 0.05), q, now)
    assert rejection is None
    assert prepared.velocity(prepared.metadata["model_window_end_s"]).max() > 0
    body.submit_trajectory(
        session,
        _model_trajectory(body, prepared),
        start_delay_s=prepared.lead_time_s,
        start_at_s=prepared.start_at_s,
    )
    deadline = time.monotonic() + 2
    while body.trajectory_status(session).phase != "succeeded":
        assert time.monotonic() < deadline
        assert body.trajectory_status(session).phase in ("submitted", "accepted")
        body.renew_control_lease(session)
        time.sleep(0.01)
    np.testing.assert_allclose(fake.q, prepared.positions[-1])
    stopped = fake.q.copy()
    for _ in range(10):
        body.renew_control_lease(session)
        time.sleep(0.01)
        np.testing.assert_allclose(fake.q, stopped)
    body.stop()
    assert fake.holding


def test_rejects_overshooting_interpolant_before_sending(station):
    body, fake = station(arm_backend="streaming_impedance")
    q = body.reset(Scene("test", "bounds")).state["joint_pos"]
    session = body.begin_trajectory_control()
    trajectory = plan(body, q)
    bad = Trajectory(
        trajectory.joints,
        trajectory.times,
        trajectory.positions,
        trajectory.model_digest,
        velocities=np.array([np.ones(7) * 2, -np.ones(7) * 2]),
    )
    with pytest.raises(ValueError, match="max_velocity"):
        body.submit_trajectory(session, bad, start_delay_s=0.02)
    assert not fake.stream
    body.stop()


@pytest.mark.parametrize("intervention", [False, True])
def test_home_streaming_accepts_small_steady_error_and_confirms_stop(
    station, monkeypatch, intervention
):
    from types import SimpleNamespace as NS
    from lia_policies.pi05_single_franka.home import HomeConfig
    from lia_workbench.experiments import pi05_single_franka as experiment

    body, fake = station(
        control_mode="expo_intervention" if intervention else "timed_trajectory",
        arm_backend="streaming_impedance",
        teleop_backend="streaming_impedance",
    )
    q = body.reset(Scene("test", "home")).state["joint_pos"]
    fake.position_offset[-1] = -0.015
    events = []
    monkeypatch.setattr(experiment, "log", events.append)
    monkeypatch.setattr(experiment, "cancelled", lambda: False)
    home = HomeConfig(tuple(q + 0.02), duration_s=0.2, timeout_s=0.6)
    with experiment._home_episode(
        body, NS(control_hz=20.0, max_state_age_s=0.3), home
    ) as records:
        result = list(records)
    assert result[-1]["event"] == "home_result"
    assert result[-1]["max_residual_rad"] == pytest.approx(0.015, abs=1e-6)
    assert result[-1]["reached"]
    assert fake.holding
    assert events[-1] == {"event": "stop", "confirmed": True}
    assert fake.states["left_streaming_controller"] == "active"
    from lia_policies.pi05_single_franka.protocol import SingleFrankaConfig
    from lia_workbench.experiments.expo_rtc_rollout import _TimedExecution

    policy = NS(settings=SingleFrankaConfig("test://5999"))
    execution = _TimedExecution(body, policy, events.append, lambda: False)
    assert body.trajectory_status(execution.session) is None
    execution.poll()
    body.stop()


def settling_arm(completion=None, *, error=0.015, velocity=0.0, reference_error=0.0):
    from types import SimpleNamespace as NS
    from lia_robots.core.trajectory_execution import TrajectoryStatus
    from lia_robots.robots.devices import fr3v2
    from lia_robots.robots.streaming_arm import StreamingArm

    arm = StreamingArm("arm", fr3v2("left"), "/state", "/left/jtc/action", 1.0)
    q = np.array([0, -0.5, 0, -1.8, 0, 1.2, 0.0])
    trajectory = Trajectory(arm.codec.joints, [0.0, 1.0], [q, q], "test")
    arm._trajectory = trajectory, 10.0, 10.0, q
    arm._completion = completion
    arm._latest_status = TrajectoryStatus("test", "accepted", 10.0, 10.01)
    arm._fresh_status = lambda: NS(
        control_id=arm._control_id,
        holding=False,
        reference_position=q + reference_error,
        reference_velocity=[0.0] * 7,
        position=q + error,
        velocity=[velocity] * 7,
        effort=[0.6] * 7,
    )
    arm._send = lambda target: None
    return arm


def test_streaming_custom_settling_waits_past_old_deadline_and_then_completes():
    from lia_robots.core.trajectory_execution import TrajectoryCompletion

    completion = TrajectoryCompletion((0.02,) * 7, (0.02,) * 7, 30.0)
    arm = settling_arm(completion, error=0.03)
    arm._sample(14.0)
    assert arm.trajectory_status().phase == "accepted"
    status = arm._fresh_status()
    status.position -= 0.015
    arm._fresh_status = lambda: status
    arm._sample(14.1)
    assert arm.trajectory_status().phase == "succeeded"


@pytest.mark.parametrize(
    "error,velocity,reference_error",
    [(0.025, 0.0, 0.0), (0.015, 0.03, 0.0), (0.015, 0.0, 0.01)],
)
def test_streaming_custom_settling_still_requires_position_velocity_and_reference(
    error, velocity, reference_error
):
    from lia_robots.core.trajectory_execution import TrajectoryCompletion

    completion = TrajectoryCompletion((0.02,) * 7, (0.02,) * 7, 30.0)
    arm = settling_arm(
        completion, error=error, velocity=velocity, reference_error=reference_error
    )
    arm._sample(40.0)
    assert arm.trajectory_status().phase == "accepted"
    with pytest.raises(TimeoutError, match="settle_timeout_s=30"):
        arm._sample(41.01)


def test_streaming_policy_trajectory_keeps_default_settling_criteria():
    arm = settling_arm()
    arm._sample(12.0)
    assert arm.trajectory_status().phase == "accepted"
    with pytest.raises(TimeoutError, match="settle_timeout_s=2"):
        arm._sample(13.01)


def test_streaming_settling_reports_static_bias_separately_from_reference_delay():
    arm = settling_arm(error=0.0127)
    with pytest.raises(TimeoutError) as caught:
        arm._sample(13.01)
    detail = str(caught.value)
    assert "signed_position_error=" in detail
    assert "controller_reference_error=[0.0" in detail
    assert "effort=[0.6" in detail
    assert "static_bias_joints=['left_fr3v2_joint1'" in detail
    arm = settling_arm(error=0.0127, reference_error=0.01)
    with pytest.raises(TimeoutError, match=r"static_bias_joints=\[\]"):
        arm._sample(13.01)


def test_hold_keeps_terminal_failure_and_its_settling_diagnostic():
    from dataclasses import replace

    arm = settling_arm()
    arm._latest_status = replace(
        arm._latest_status, phase="failed", detail="joint7 static bias"
    )
    holds = []
    arm._set_hold = holds.append
    arm.hold()
    assert holds == [True]
    assert arm.trajectory_status().phase == "failed"
    assert arm.trajectory_status().detail == "joint7 static bias"
    arm._latest_status = replace(arm._latest_status, phase="accepted")
    arm.hold()
    assert arm.trajectory_status().phase == "cancelled"


def test_streaming_settling_timeout_fails_submission_and_requests_hold(monkeypatch):
    from types import SimpleNamespace as NS
    from lia_robots.core.trajectory_execution import TrajectoryCompletion
    from lia_robots.robots import streaming_arm

    completion = TrajectoryCompletion((0.02,) * 7, (0.02,) * 7, 30.0)
    arm = settling_arm(completion, error=0.025)
    holds, faults = [], []
    arm._set_hold = holds.append
    arm._fault = faults.append
    monkeypatch.setattr(streaming_arm, "time", NS(monotonic=lambda: 41.01))
    arm._tick()
    assert arm.trajectory_status().phase == "failed"
    assert "position_error=" in arm.trajectory_status().detail
    assert "settle_timeout_s=30" in faults[0]
    assert holds == [True]
    assert arm._trajectory is None and arm._mode == "fault"


@pytest.mark.parametrize(
    "field,value",
    [
        ("position_tolerance", ()),
        ("position_tolerance", (0.0,) * 7),
        ("position_tolerance", (float("nan"),) * 7),
        ("velocity_tolerance", (-0.1,) * 7),
        ("velocity_tolerance", (float("inf"),) * 7),
        ("velocity_tolerance", (0.02,) * 6),
        ("timeout_s", 0.0),
        ("timeout_s", float("nan")),
    ],
)
def test_invalid_completion_conditions_cannot_be_constructed(field, value):
    from lia_robots.core.trajectory_execution import TrajectoryCompletion

    values = dict(
        position_tolerance=(0.02,) * 7,
        velocity_tolerance=(0.02,) * 7,
        timeout_s=30.0,
    )
    with pytest.raises(ValueError, match="completion"):
        TrajectoryCompletion(**{**values, field: value})

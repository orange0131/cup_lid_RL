import time
import uuid

import numpy as np
import pytest

from inspect_robots.scene import Scene
from lia_robots.core.ros import Ros
from lia_robots.robots.devices import fr3v2
from lia_robots.robots.franka_single import franka_single


class FakeStation:
    def __init__(self, namespace):
        from controller_manager_msgs.msg import ControllerState
        from controller_manager_msgs.srv import (
            ConfigureController,
            ListControllers,
            LoadController,
            SwitchController,
        )
        from control_msgs.msg import JointTrajectoryControllerState
        from sensor_msgs.msg import JointState
        from trajectory_msgs.msg import JointTrajectoryPoint
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionServer, GoalResponse
        from rclpy.callback_groups import ReentrantCallbackGroup

        self.ros = Ros("fake_gello_" + uuid.uuid4().hex[:8])
        self.states = {"left_arm_controller": "active"}
        self.switches = []
        self.commands = []
        self.q = np.array([0, -0.5, 0, -1.8, 0, 1.2, 0.0])
        self.reference = self.q.copy()
        self.names = list(fr3v2("left").joints)
        self.feedback_enabled = True
        self.accept_commands = True
        self.goals = []
        self.switch_delay = 0.0
        self.reject_switch = False
        node = self.ros.node
        self.state_pub = node.create_publisher(JointState, namespace + "/state", 10)
        self.feedback_pub = node.create_publisher(
            JointTrajectoryControllerState,
            namespace + "/left_gello_controller/controller_state",
            1,
        )

        def load(request, response):
            self.states[request.name] = "unconfigured"
            response.ok = True
            return response

        def configure(request, response):
            self.states[request.name] = "inactive"
            response.ok = True
            return response

        def listing(request, response):
            response.controller = [
                ControllerState(
                    name=name,
                    state=state,
                    claimed_interfaces=[n + "/effort" for n in self.names]
                    if state == "active"
                    else [],
                )
                for name, state in self.states.items()
            ]
            return response

        def switching(request, response):
            time.sleep(self.switch_delay)
            self.switches.append(
                (
                    list(request.activate_controllers),
                    list(request.deactivate_controllers),
                )
            )
            if self.reject_switch:
                response.ok = False
                return response
            for name in request.deactivate_controllers:
                self.states[name] = "inactive"
            for name in request.activate_controllers:
                self.states[name] = "active"
            self.reference = self.q.copy()
            response.ok = True
            return response

        for service, verb, callback in [
            (LoadController, "load_controller", load),
            (ConfigureController, "configure_controller", configure),
            (ListControllers, "list_controllers", listing),
            (SwitchController, "switch_controller", switching),
        ]:
            node.create_service(
                service,
                namespace + "/controller_manager/" + verb,
                callback,
                callback_group=ReentrantCallbackGroup(),
            )

        def execute(handle):
            trajectory = handle.request.trajectory
            self.goals.append(trajectory)
            self.q = np.asarray(trajectory.points[-1].positions)
            handle.succeed()
            return FollowJointTrajectory.Result()

        self.action = ActionServer(
            node,
            FollowJointTrajectory,
            namespace + "/left_arm_controller/follow_joint_trajectory",
            execute,
            goal_callback=lambda _: GoalResponse.ACCEPT
            if self.states["left_arm_controller"] == "active"
            else GoalResponse.REJECT,
            callback_group=ReentrantCallbackGroup(),
        )

        def command(message):
            self.commands.append(message)
            if self.accept_commands:
                self.reference = np.array(message.positions)
                self.q = self.reference.copy()

        node.create_subscription(
            JointTrajectoryPoint,
            namespace + "/left_gello_controller/command",
            command,
            1,
        )

        def publish():
            stamp = node.get_clock().now().to_msg()
            state = JointState(
                name=self.names, position=self.q.tolist(), velocity=[0.0] * 7
            )
            state.header.stamp = stamp
            self.state_pub.publish(state)
            if (
                self.states.get("left_gello_controller") == "active"
                and self.feedback_enabled
            ):
                m = JointTrajectoryControllerState(joint_names=self.names)
                m.header.stamp = stamp
                m.reference.positions = self.reference.tolist()
                m.reference.velocities = [0.0] * 7
                m.feedback.positions = self.q.tolist()
                m.feedback.velocities = [0.0] * 7
                self.feedback_pub.publish(m)

        node.create_timer(0.01, publish, callback_group=ReentrantCallbackGroup())

    def close(self):
        self.ros.close()


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    ns = "/gello_test_" + uuid.uuid4().hex[:8]
    fake = FakeStation(ns)
    body = franka_single(
        robot_id="test",
        device_id=ns,
        cameras={
            "cam1": {"topic": ns + "/unavailable/cam1", "height": 530, "width": 848},
        },
        with_cameras=False,
        control_mode="gello_impedance",
        startup_timeout_s=2.0,
        hold_timeout_s=0.2,
        left_arm={
            "state_topic": ns + "/state",
            "action": ns + "/left_arm_controller/follow_joint_trajectory",
        },
    )
    try:
        yield body, fake
    finally:
        try:
            body.close()
        finally:
            fake.close()


def wait_applied(body):
    end = time.monotonic() + 1
    while not body.joint_target_applied():
        assert time.monotonic() < end
        time.sleep(0.005)


def test_streams_positions_without_trajectory_and_restores_controller(station):
    body, fake = station
    observation = body.reset(Scene("test", "GELLO"))
    assert "timed_trajectory" not in body.info.capabilities
    with pytest.raises(NotImplementedError):
        body.begin_trajectory_control()
    target = observation.state["joint_pos"] + 0.005
    body.submit_joint_target(target)
    wait_applied(body)
    np.testing.assert_allclose(body.get_observation().state["joint_pos"], target)
    assert all(not m.velocities and not m.accelerations for m in fake.commands)
    with pytest.raises(ValueError, match="displacement"):
        body.submit_joint_target(target + 0.1)
    body.stop()
    body.close()
    assert fake.switches == [
        (["left_gello_controller"], ["left_arm_controller"]),
        (["left_arm_controller"], ["left_gello_controller"]),
    ]


def test_reading_feedback_does_not_renew_stream_lease(station):
    from inspect_robots.errors import EmbodimentFault

    body, fake = station
    q = body.reset(Scene("test", "GELLO")).state["joint_pos"]
    body.submit_joint_target(q + 0.005)
    wait_applied(body)
    end = time.monotonic() + 1
    while time.monotonic() < end:
        try:
            body.get_observation()
        except EmbodimentFault:
            break
        time.sleep(0.01)
    with pytest.raises(EmbodimentFault):
        body.submit_joint_target(q)
    body.stop()


def test_stale_native_feedback_cannot_confirm_a_target(station):
    body, fake = station
    q = body.reset(Scene("test", "GELLO")).state["joint_pos"]
    fake.feedback_enabled = False
    time.sleep(0.15)
    with pytest.raises(RuntimeError, match="stale"):
        body.joint_target_applied()
    fake.feedback_enabled = True
    time.sleep(0.03)
    body.submit_joint_target(q, hold=True)
    wait_applied(body)


def test_expo_handoff_fences_old_session_and_preserves_one_device_owner(
    tmp_path, monkeypatch
):
    from inspect_robots.errors import SafetyAbort
    from lia_robots.core.motion import Trajectory

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    ns = "/expo_handoff_" + uuid.uuid4().hex[:8]
    fake = FakeStation(ns)
    body = franka_single(
        robot_id="test",
        device_id=ns,
        cameras={},
        control_mode="expo_intervention",
        startup_timeout_s=2.0,
        hold_timeout_s=0.5,
        left_arm={
            "state_topic": ns + "/state",
            "action": ns + "/left_arm_controller/follow_joint_trajectory",
        },
    )
    try:
        q = body.reset(Scene("test", "handoff")).state["joint_pos"]
        assert not fake.switches
        session = body.begin_trajectory_control()
        plan = Trajectory(
            tuple(fr3v2("left").joints),
            np.array([0.0, 0.05]),
            np.array([q, q]),
            body.model.digest,
        )
        fake.switch_delay = 0.08
        started = time.monotonic()
        body.request_control_mode("gello")
        assert time.monotonic() - started < 0.05
        with pytest.raises((SafetyAbort, RuntimeError)):
            body.submit_trajectory(session, plan, start_delay_s=0.02)
        with pytest.raises(SafetyAbort):
            body.submit_joint_target(q)
        assert not body.control_mode_ready()
        deadline = time.monotonic() + 1
        while not body.control_mode_ready():
            body.get_observation()
            assert time.monotonic() < deadline
            time.sleep(0.01)
        with pytest.raises(SafetyAbort):
            body.begin_trajectory_control()
        body.submit_joint_target(q + 0.005)
        wait_applied(body)
        body.stop()
        body.request_control_mode("policy")
        while not body.control_mode_ready():
            time.sleep(0.01)
        renewed = body.begin_trajectory_control()
        assert renewed != session
        with pytest.raises(SafetyAbort):
            body.submit_joint_target(q)
        body.stop()
        assert len(fake.switches) == 2
        body.request_control_mode("gello")
        while not body.control_mode_ready():
            time.sleep(0.01)
        body.submit_joint_target(q, hold=True)
        wait_applied(body)
        body.stop()
        body.reset(Scene("next_episode", "prepare or Home"))
        assert fake.states["left_arm_controller"] == "active"
        assert fake.states["left_gello_controller"] == "inactive"
        assert body.begin_trajectory_control() != renewed
        body.stop()
    finally:
        try:
            body.close()
        finally:
            fake.close()

from dataclasses import replace
import time
from types import SimpleNamespace as NS
import uuid

import numpy as np
import pytest

from inspect_robots.scene import Scene
from lia_robots.core.motion import Trajectory
from lia_robots.core.trajectory_execution import TrajectoryStatus
from lia_robots.robots.arm_hand import ArmHand
from lia_robots.robots.devices import fr3v2, sharpa
from lia_robots.robots.franka_single_sharpa import (
    franka_single_sharpa,
    franka_single_sharpa_arm,
)


class Part:
    def __init__(self, codec, q):
        self.codec, self.q = codec, np.array(q)
        self.max_velocity = 1.0
        self.commands, self.holds = [], 0
        self.status = TrajectoryStatus("test", "accepted", 10.0)

    def state(self):
        return self.q, 10000000000

    def command(self, q, period_s):
        self.commands.append(np.array(q))
        self.q = np.array(q)

    def hold(self):
        self.holds += 1

    def _hold_target(self):
        return self.q

    def submit_trajectory(self, positions, times, **kwargs):
        self.submitted = positions, times, kwargs
        return self.status

    def trajectory_status(self):
        return self.status


def group():
    arm = Part(fr3v2("left"), [0.0, -0.5, 0.0, -1.8, 0.0, 1.2, 0.0])
    hand = Part(sharpa("left"), np.zeros(22))
    combined = ArmHand(arm, hand)
    errors = []
    combined._fault = errors.append
    return combined, arm, hand, errors


def test_same_timeline_splits_seven_arm_and_twenty_two_hand_targets(monkeypatch):
    combined, arm, hand, errors = group()
    q = combined.state()[0]
    monkeypatch.setattr(time, "monotonic", lambda: 10.0)
    combined.submit_trajectory(
        np.array([q, q + 0.02]), np.array([0.0, 1.0]), start_delay_s=0.05
    )
    assert arm.submitted[0].shape == (2, 7)
    assert arm.submitted[2]["start_at_s"] == 10.0
    monkeypatch.setattr(time, "monotonic", lambda: 10.55)
    combined._tick()
    np.testing.assert_allclose(hand.commands[-1], np.full(22, 0.01))
    combined.hold()
    before = len(hand.commands)
    combined._tick()
    assert len(hand.commands) == before and arm.holds == hand.holds == 1
    assert not errors


def test_unaccepted_or_failed_arm_cannot_continue_hand_motion(monkeypatch):
    combined, arm, hand, errors = group()
    q = combined.state()[0]
    arm.status = replace(arm.status, phase="submitted")
    combined.submit_trajectory(
        np.array([q, q + 0.02]), np.array([0.0, 1.0]), start_delay_s=0.05
    )
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    combined._tick()
    assert not hand.commands
    arm.status = replace(arm.status, phase="failed")
    combined._tick()
    assert errors and arm.holds == hand.holds == 1
    assert combined._timed is None


def test_arm_hand_replacement_reference_keeps_both_timelines_despite_tracking_lag(
    monkeypatch,
):
    combined, arm, hand, errors = group()
    q = combined.state()[0].copy()
    monkeypatch.setattr(time, "monotonic", lambda: 10.0)
    combined.submit_trajectory(
        np.array([q, q + 0.02]), np.array([0.0, 1.0]), start_delay_s=0.05
    )
    arm.q[-1] -= 0.04
    hand.q[11] -= 0.0493
    np.testing.assert_allclose(combined.trajectory_reference(10.55), q + 0.01)
    combined.hold()
    np.testing.assert_allclose(
        combined.trajectory_reference(10.55), combined.state()[0]
    )
    assert not errors


def test_hand_speed_is_bounded_without_retiming():
    combined, _, _, _ = group()
    q = combined.state()[0]
    target = q.copy()
    target[7] += 0.2
    with pytest.raises(ValueError, match="speed limit"):
        combined.submit_trajectory(
            np.array([q, target]), np.array([0.0, 0.01]), start_delay_s=0.05
        )


def test_fault_callback_does_not_hold_joint_group_lock(monkeypatch):
    import threading

    combined, arm, _, _ = group()
    q = combined.state()[0]
    combined.submit_trajectory(
        np.array([q, q + 0.02]), np.array([0.0, 1.0]), start_delay_s=0.05
    )
    acquired = []

    def callback(_):
        def acquire():
            locked = combined._guard.acquire(timeout=0.1)
            acquired.append(locked)
            if locked:
                combined._guard.release()

        worker = threading.Thread(target=acquire)
        worker.start()
        worker.join(0.5)

    combined._fault = callback
    arm.status = replace(arm.status, phase="failed")
    combined._tick()
    assert acquired == [True]


def test_missing_hand_feedback_cannot_prevent_arm_stop():
    combined, arm, hand, _ = group()

    def missing():
        raise ValueError("no measured hand state")

    hand._hold_target = missing
    with pytest.raises(ValueError, match="no measured hand"):
        combined.hold()
    assert arm.holds == 1 and combined._timed is None


def test_operator_receipt_is_unavailable_before_any_target_is_submitted():
    combined, _, hand, _ = group()
    hand.state = lambda: pytest.fail("no pending target needs a hand receipt")
    assert not combined.applied()


def operator_group():
    combined, arm, hand, _ = group()
    clock, arm_commands = NS(now=10_000_000_000), []
    hand._ros = NS(clock=NS(now_ns=lambda: clock.now))
    hand.state = lambda: (hand.q, clock.now)
    arm.command_target = lambda *args, **kwargs: arm_commands.append((args, kwargs))
    combined.command_target(combined.state()[0], 1 / 30, hold=True)
    return combined, arm, hand, clock, arm_commands


def test_operator_hold_renewal_only_refreshes_hand_and_stop_revokes_it():
    combined, arm, hand, clock, arm_commands = operator_group()
    sent = combined._hand_sent_ns
    for _ in range(30):
        clock.now += 33_333_333
        assert combined.renew_operator_hold()
    assert len(arm_commands) == 1
    assert len(hand.commands) == 31
    assert all(np.array_equal(q, hand.commands[0]) for q in hand.commands)
    assert combined._hand_sent_ns == sent
    combined.hold()
    count = len(hand.commands)
    assert not combined.renew_operator_hold()
    combined._tick()
    assert len(hand.commands) == count


@pytest.mark.parametrize("failure", ["stale", "future", "drift"])
def test_operator_hold_cannot_renew_without_fresh_matching_feedback(failure):
    combined, _, hand, clock, _ = operator_group()
    if failure == "drift":
        hand.q = hand.q + 0.021
    else:
        hand.state = lambda: (hand.q, 10_000_000_000)
        clock.now += 101_000_000 if failure == "stale" else -1
    count = len(hand.commands)
    with pytest.raises(RuntimeError, match="stale|drifted"):
        combined.renew_operator_hold()
    assert len(hand.commands) == count


def test_human_target_revokes_previous_operator_hold_renewal():
    combined, _, hand, _, arm_commands = operator_group()
    target = combined.state()[0] + 0.001
    combined.command_target(target, 1 / 30)
    assert not combined.renew_operator_hold()
    assert len(arm_commands) == 2 and len(hand.commands) == 2


def test_ros_operator_hold_keeps_hand_enabled_only_while_client_renews(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from sensor_msgs.msg import JointState

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_streaming_arm import StreamingStation, until

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    ns = "/sharpa_hold_lease_" + uuid.uuid4().hex[:8]
    fake = StreamingStation(ns)
    hand = NS(q=np.zeros(22), last_command=None, enabled=True, stops=0, resumes=0)
    publisher = fake.ros.node.create_publisher(JointState, ns + "/hand/state", 10)

    def publish():
        if (
            hand.last_command is not None
            and time.monotonic() - hand.last_command > 0.5
            and hand.enabled
        ):
            hand.enabled = False
            hand.stops += 1
        msg = JointState(name=list(sharpa("left").wire), position=hand.q.tolist())
        msg.header.stamp = fake.ros.node.get_clock().now().to_msg()
        publisher.publish(msg)

    def command(msg):
        if not hand.enabled:
            hand.resumes += 1
        hand.enabled = True
        hand.last_command = time.monotonic()
        hand.q = sharpa("left").decode(msg)

    fake.ros.node.create_timer(1 / 30, publish)
    fake.ros.node.create_subscription(JointState, ns + "/hand/command", command, 10)
    body = franka_single_sharpa(
        robot_id="test",
        device_id=ns,
        hand_device_id=ns + "/hand",
        cameras={},
        startup_timeout_s=2,
        left_arm=dict(
            state_topic=ns + "/state",
            action=ns + "/left_arm_controller/follow_joint_trajectory",
        ),
        left_hand=dict(
            state_topic=ns + "/hand/state", command_topic=ns + "/hand/command"
        ),
    )
    try:
        q = body.reset(Scene("test", "test")).state["joint_pos"]
        body.submit_joint_target(q, hold=True)
        until(body.joint_target_applied)
        streams = len(fake.stream)
        stops, resumes = hand.stops, hand.resumes
        deadline = time.monotonic() + 1.2
        while time.monotonic() < deadline:
            assert body.renew_joint_target()
            time.sleep(1 / 30)
        assert hand.enabled and hand.stops == stops and hand.resumes == resumes
        assert len(fake.stream) == streams
        body.stop()
        until(lambda: not hand.enabled)
        assert hand.stops == stops + 1
        assert not body.renew_joint_target()
    finally:
        try:
            body.close()
        finally:
            fake.close()


def test_arm_component_preserves_station_settings_without_hand_interfaces():
    body = franka_single_sharpa_arm(
        robot_id="station",
        device_id="test-arm",
        hand_device_id="test-hand",
        left_arm=dict(max_velocity=0.7),
        cameras={"unused": dict(topic="/unused/image", height=10, width=10)},
    )
    try:
        assert body.info.action_space.shape == (7,)
        assert body.info.action_space.semantics.dim_labels == fr3v2("left").joints
        assert body.info.control_hz == 30
        assert len(body.model.state_coordinates) == 7
        assert body._device_ids == ("test-arm",)
        assert body._trajectory_group.name == "left_arm"
        assert body._groups[0].max_velocity == 0.7
        assert not body._sensors
    finally:
        body.close()


@pytest.mark.parametrize("intervention", [False, True])
def test_bounded_operator_goal_keeps_hand_step_and_feedback_contract(
    tmp_path, monkeypatch, intervention
):
    from pathlib import Path
    from sensor_msgs.msg import JointState

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_streaming_arm import StreamingStation, until

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    ns = "/sharpa_joint_goal_" + uuid.uuid4().hex[:8]
    fake = StreamingStation(ns)
    codec = sharpa("left")
    hand_q = np.zeros(22)
    publisher = fake.ros.node.create_publisher(JointState, ns + "/hand/state", 10)

    def publish():
        msg = JointState(name=list(codec.wire), position=hand_q.tolist())
        msg.header.stamp = fake.ros.node.get_clock().now().to_msg()
        publisher.publish(msg)

    def command(msg):
        hand_q[:] = codec.decode(msg)

    fake.ros.node.create_timer(1 / 30, publish)
    fake.ros.node.create_subscription(JointState, ns + "/hand/command", command, 10)
    body = franka_single_sharpa(
        robot_id="test",
        device_id=ns,
        hand_device_id=ns + "/hand",
        cameras={},
        startup_timeout_s=2,
        intervention=intervention,
        left_arm=dict(
            state_topic=ns + "/state",
            action=ns + "/left_arm_controller/follow_joint_trajectory",
            max_velocity=1.0,
        ),
        left_hand=dict(
            state_topic=ns + "/hand/state", command_topic=ns + "/hand/command"
        ),
    )
    try:
        q = body.reset(Scene("test", "arm goal and hand step")).state["joint_pos"]
        if intervention:
            body.request_control_mode("gello")
            until(body.control_mode_ready)
        target = q + np.r_[np.full(7, 0.3), np.full(22, 0.01)]
        body.submit_joint_target(target, velocity_limit=0.72)
        until(body.joint_target_applied)
        assert len(fake.joint_goals) == 1
        np.testing.assert_allclose(fake.joint_goals[0].target.positions, target[:7])
        np.testing.assert_allclose(hand_q, target[7:])
        np.testing.assert_allclose(
            body.joint_target_feedback()["reference_position"], target[:7]
        )
        with pytest.raises(ValueError, match="hand target exceeds"):
            body.submit_joint_target(
                target + np.r_[np.zeros(7), np.full(22, 0.1)], velocity_limit=0.72
            )
        assert len(fake.joint_goals) == 1
        body.stop()
    finally:
        try:
            body.close()
        finally:
            fake.close()


def test_sharpa_intervention_handoff_revokes_timed_session_and_confirms_both_parts(
    tmp_path, monkeypatch
):
    from sensor_msgs.msg import JointState
    from test_streaming_arm import StreamingStation, until

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    ns = "/sharpa_intervention_" + uuid.uuid4().hex[:8]
    fake = StreamingStation(ns)
    hand = NS(q=np.zeros(22), enabled=True)
    publisher = fake.ros.node.create_publisher(JointState, ns + "/hand/state", 10)

    def publish():
        if hand.enabled:
            msg = JointState(name=list(sharpa("left").wire), position=hand.q.tolist())
            msg.header.stamp = fake.ros.node.get_clock().now().to_msg()
            publisher.publish(msg)

    def command(message):
        hand.q = sharpa("left").decode(message)

    fake.ros.node.create_timer(0.005, publish)
    fake.ros.node.create_subscription(JointState, ns + "/hand/command", command, 10)
    body = franka_single_sharpa(
        intervention=True,
        robot_id="test",
        device_id=ns,
        hand_device_id=ns + "/hand",
        cameras={},
        startup_timeout_s=2,
        left_arm=dict(
            state_topic=ns + "/state",
            action=ns + "/left_arm_controller/follow_joint_trajectory",
        ),
        left_hand=dict(
            state_topic=ns + "/hand/state", command_topic=ns + "/hand/command"
        ),
    )
    try:
        body.reset(Scene("test", "test"))
        old = body.begin_trajectory_control()
        body.request_control_mode("gello")
        until(body.control_mode_ready)
        with pytest.raises(Exception, match="session|control"):
            body.renew_control_lease(old)
        q = body.get_observation().state["joint_pos"]
        body.submit_joint_target(q + 0.001)
        until(body.joint_target_applied)
        np.testing.assert_allclose(hand.q, q[7:] + 0.001)
        body.stop()
        body.request_control_mode("policy")
        until(body.control_mode_ready)
        new = body.begin_trajectory_control()
        assert old != new
        body.stop()
    finally:
        body.close()
        fake.close()


@pytest.mark.parametrize("hand_feedback", [False, True])
def test_sharpa_home_reaches_arm_target_with_missing_or_out_of_bounds_hand(
    tmp_path, monkeypatch, hand_feedback
):
    import json
    from dataclasses import asdict
    from pathlib import Path

    from omegaconf import OmegaConf
    from sensor_msgs.msg import JointState

    from lia_robots.core.lock import DeviceLock
    from lia_robots.robots.franka_single_sharpa import config
    from lia_workbench.experiments import pi05_single_franka as experiment

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_streaming_arm import StreamingStation

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    ns = "/arm_home_test_" + uuid.uuid4().hex[:8]
    fake = StreamingStation(ns)
    commands, events = [], []
    fake.ros.node.create_subscription(
        JointState, ns + "/hand/command", commands.append, 10
    )
    if hand_feedback:
        publisher = fake.ros.node.create_publisher(JointState, ns + "/hand/state", 10)
        position = np.zeros(22)
        position[1] = -0.36145

        def publish():
            message = JointState(name=list(sharpa("left").wire), position=position)
            message.header.stamp = fake.ros.node.get_clock().now().to_msg()
            publisher.publish(message)

        fake.ros.node.create_timer(0.005, publish)
    cfg = config(
        robot_id="test",
        device_id=ns,
        hand_device_id=ns + "/hand",
        startup_timeout_s=2.0,
        left_arm=dict(
            state_topic=ns + "/state",
            action=ns + "/left_arm_controller/follow_joint_trajectory",
        ),
        left_hand=dict(
            state_topic=ns + "/hand/state", command_topic=ns + "/hand/command"
        ),
        cameras={"unused": dict(topic=ns + "/image", height=10, width=10)},
    )
    robot_file = tmp_path / "robot.yaml"
    OmegaConf.save(OmegaConf.structured(cfg), robot_file)
    home_file = tmp_path / "home.json"
    target = fake.q - 0.01
    home_file.write_text(
        json.dumps(
            dict(
                schema="mix_drinks/drag_teaching_home/v1",
                side="left",
                joint_position_rad=target.tolist(),
            )
        )
    )
    monkeypatch.setattr(experiment, "log", events.append)
    monkeypatch.setattr(experiment, "cancelled", lambda: False)
    hand_lock = DeviceLock()
    hand_lock.acquire((cfg.hand_device_id,))
    try:
        with experiment.experiment(
            dict(
                mode="home",
                robot_profile="left_fr3_sharpa_position_v2",
                robot_config=str(robot_file),
                home_file=str(home_file),
                home_duration_s=0.2,
                policy={"checkpoint_ref": "/missing-checkpoint"},
            )
        ) as records:
            result = list(records)
        assert result[-1]["event"] == "home_result" and result[-1]["reached"]
        np.testing.assert_allclose(fake.q, target, atol=0.005)
        assert fake.holding and fake.stream
        assert not commands
        setup = next(e for e in events if e.get("event") == "experiment_setup")
        assert tuple(setup["controlled_joints"]) == fr3v2("left").joints
        assert not setup["home_config"]["hold_other_joints"]
        assert setup["body_config"] == asdict(cfg)
        assert any(e.get("event") == "stop" and e["confirmed"] for e in events)
    finally:
        hand_lock.release()
        fake.close()


@pytest.mark.parametrize("recover", [False, True])
def test_full_sharpa_startup_recovers_only_when_explicitly_requested(
    tmp_path, monkeypatch, recover
):
    from pathlib import Path

    from inspect_robots.errors import EmbodimentFault
    from sensor_msgs.msg import JointState

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_streaming_arm import StreamingStation, until

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    ns = "/sharpa_recovery_test_" + uuid.uuid4().hex[:8]
    fake = StreamingStation(ns)
    hand = NS(q=np.zeros(22), commands=[])
    hand.q[1] = -0.361434
    initial_hand = hand.q.copy()
    publisher = fake.ros.node.create_publisher(JointState, ns + "/hand/state", 10)

    def publish():
        message = JointState(
            name=list(sharpa("left").wire),
            position=hand.q.tolist(),
            velocity=[0.0] * 22,
        )
        message.header.stamp = fake.ros.node.get_clock().now().to_msg()
        publisher.publish(message)

    def command(message):
        hand.q = sharpa("left").decode(message)
        hand.commands.append(hand.q.copy())

    fake.ros.node.create_timer(0.005, publish)
    fake.ros.node.create_subscription(JointState, ns + "/hand/command", command, 10)
    body = franka_single_sharpa(
        robot_id="test",
        device_id=ns,
        hand_device_id=ns + "/hand",
        recover_hand=recover,
        cameras={},
        startup_timeout_s=2,
        left_arm=dict(
            state_topic=ns + "/state",
            action=ns + "/left_arm_controller/follow_joint_trajectory",
            max_velocity=1.0,
        ),
        left_hand=dict(
            state_topic=ns + "/hand/state", command_topic=ns + "/hand/command"
        ),
    )
    try:
        if not recover:
            with pytest.raises(EmbodimentFault, match="outside bounds"):
                body.reset(Scene("test", "test"))
            assert not hand.commands
            return
        observation = body.reset(Scene("test", "test"))
        assert observation.state["joint_pos"].shape == (29,)
        assert body._groups[0].hand.recovery_report["confirmed"]
        assert hand.commands[0][1] == pytest.approx(-0.3391)
        assert np.max(np.abs(hand.commands[0] - initial_hand)) == pytest.approx(
            0.022334
        )
        q = observation.state["joint_pos"]
        trajectory = Trajectory(
            tuple(c.model_joint for c in body.model.state_coordinates),
            np.array([0.0, 0.2]),
            np.array([q, q + 0.01]),
            body.model.digest,
        )
        session = body.begin_trajectory_control()
        body.submit_trajectory(session, trajectory, start_delay_s=0.05)
        until(lambda: bool(fake.stream) and hand.q[1] > -0.335)
        body.stop()
        assert fake.holding
        assert all(
            np.all(q >= sharpa("left").lower) and np.all(q <= sharpa("left").upper)
            for q in hand.commands
        )
    finally:
        try:
            body.close()
        except EmbodimentFault:
            assert not recover
        finally:
            fake.close()


@pytest.mark.parametrize(
    "expire,home,continuous",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, "hand", False),
        (False, False, True),
        (False, False, "adaptive"),
    ],
)
def test_real_ros_stream_and_hand_topics_stop_together(
    tmp_path, monkeypatch, expire, home, continuous
):
    from pathlib import Path

    from sensor_msgs.msg import JointState

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_streaming_arm import StreamingStation, until

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    ns = "/arm_hand_test_" + uuid.uuid4().hex[:8]
    fake = StreamingStation(ns)
    hand = NS(q=np.zeros(22), commands=[], offset=np.zeros(22))
    if home or continuous:
        hand.q = (sharpa("left").lower + sharpa("left").upper) / 2
    initial_hand = hand.q.copy()
    publisher = fake.ros.node.create_publisher(JointState, ns + "/hand/state", 10)

    def publish():
        msg = JointState(name=list(sharpa("left").wire), position=hand.q.tolist())
        msg.header.stamp = fake.ros.node.get_clock().now().to_msg()
        publisher.publish(msg)

    def command(msg):
        hand.q = sharpa("left").decode(msg) + hand.offset
        hand.commands.append(hand.q.copy())

    fake.ros.node.create_subscription(JointState, ns + "/hand/command", command, 10)
    fake.ros.node.create_timer(0.005, publish)
    body = franka_single_sharpa(
        robot_id="test",
        device_id=ns,
        hand_device_id=ns + "/hand",
        cameras={},
        startup_timeout_s=3.0,
        left_arm=dict(
            state_topic=ns + "/state",
            action=ns + "/left_arm_controller/follow_joint_trajectory",
        ),
        left_hand=dict(
            state_topic=ns + "/hand/state",
            command_topic=ns + "/hand/command",
            hold_tolerance=0.01,
        ),
    )
    try:
        if home:
            from lia_policies.pi05_single_franka.home import HomeConfig
            from lia_workbench.experiments import pi05_single_franka as experiment

            monkeypatch.setattr(experiment, "log", lambda _: None)
            monkeypatch.setattr(experiment, "cancelled", lambda: False)
            hand_only = home == "hand"
            initial_arm = fake.q.copy()
            target = initial_hand + 0.01 if hand_only else initial_arm - 0.01
            home_cfg = HomeConfig(
                tuple(target),
                duration_s=0.15,
                hold_other_joints=True,
                **({"joint_names": sharpa("left").joints} if hand_only else {}),
            )
            operation = "hand_prepare" if hand_only else "home"
            with experiment._home_episode(
                body,
                NS(control_hz=30, max_state_age_s=0.3),
                home_cfg,
                operation=operation,
            ) as records:
                result = list(records)
            assert (
                result[-1]["event"] == operation + "_result" and result[-1]["reached"]
            )
            np.testing.assert_allclose(
                fake.q, initial_arm if hand_only else target, atol=0.005
            )
            assert hand.commands
            if hand_only:
                np.testing.assert_allclose(hand.q, target, atol=0.005)
            else:
                np.testing.assert_allclose(
                    hand.commands, np.tile(initial_hand, (len(hand.commands), 1))
                )
            assert fake.holding
            return
        observation = body.reset(Scene("test", "test"))
        q = observation.state["joint_pos"]
        assert q.shape == (29,) and body.info.control_hz == 30
        coordinates = body.model.state_coordinates
        labels = tuple(body.info.action_space.semantics.dim_labels)
        order = [labels.index(c.joint) for c in coordinates]
        trajectory = Trajectory(
            tuple(c.model_joint for c in coordinates),
            np.array([0.0, 0.3]),
            np.array([q[order], (q + 0.01)[order]]),
            body.model.digest,
        )
        session = body.begin_trajectory_control()
        if continuous:
            from dataclasses import asdict
            from lia_policies.pi05_single_franka.protocol import SingleFrankaConfig
            from lia_policies.pi05_single_franka.rtc import RtcController
            from lia_workbench.experiments.pi05_single_franka import _model_trajectory

            values = asdict(SingleFrankaConfig("test://sharpa"))
            values.update(
                control_hz=30.0,
                execute_steps=8,
                min_keep_steps=8,
                refill_ratio=0.8,
                lead_time_s=0.05,
                handoff_blend_steps=4,
                joint_names=labels,
                envelope=(q - 1.0, q + 1.0),
            )
            scheduler = RtcController(
                NS(**values),
                body.info.action_space,
                started_at=time.monotonic(),
                align_source_time=True,
            )
            pending = None
            accepted = 0
            adaptive_bridges = 0
            origin = time.monotonic()
            deadline = origin + 3.0
            while time.monotonic() < deadline:
                body.renew_control_lease(session)
                status = body.trajectory_status(session)
                if status is not None:
                    assert status.phase in ("submitted", "accepted", "succeeded")
                if pending is not None and status.phase in ("accepted", "succeeded"):
                    scheduler.commit(pending, status.submitted_at_s)
                    adaptive_bridges += pending.metadata["adaptive_bridge"]
                    pending = None
                    accepted += 1
                    fake.position_offset[-1] = -0.0133
                    hand.offset[11] = -0.0493
                now = time.monotonic()
                current = body.get_observation().state["joint_pos"]
                scheduler.check(current, now)
                if pending is None and scheduler.due(now):
                    receipt = dict(
                        inference_id=str(accepted),
                        source_state_time_s=now - 0.05,
                        source_image_times_s={"cam0": now - 0.05},
                    )
                    actions = (
                        q
                        + (now - origin - 0.05 + np.arange(1, 51)[:, None] / 30) * 0.01
                    )
                    if continuous == "adaptive":
                        actions[:, 6] += 0.28
                    planned, rejection = scheduler.prepare(
                        (
                            actions,
                            receipt,
                            now - 0.05,
                        ),
                        current,
                        now,
                    )
                    assert rejection is None
                    body.submit_trajectory(
                        session,
                        _model_trajectory(body, planned),
                        start_delay_s=planned.lead_time_s,
                        start_at_s=planned.start_at_s,
                    )
                    pending = planned
                time.sleep(1 / 30)
            assert accepted >= 8
            assert hand.commands
            if continuous == "adaptive":
                assert adaptive_bridges > 0
                assert scheduler.active.peaks()[0].max() <= 1.0 + 1e-9
            np.testing.assert_allclose(
                scheduler.active.velocity(
                    scheduler.active.metadata["model_window_end_s"]
                ),
                0.01,
                atol=1e-6,
            )
            hand.offset[:] = 0
            body.stop()
            assert fake.holding
            return
        body.submit_trajectory(session, trajectory, start_delay_s=0.05)
        until(lambda: bool(fake.stream) and np.max(hand.q) > 0.003)
        if expire:
            until(lambda: fake.holding)
        body.stop()
        count = len(hand.commands)
        time.sleep(0.07)
        assert len(hand.commands) == count
        assert fake.holding
    finally:
        body.close()
        fake.close()

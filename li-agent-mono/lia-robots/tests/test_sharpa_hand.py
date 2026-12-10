import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
from sensor_msgs.msg import JointState

from lia_robots.robots.devices import sharpa
from lia_robots.robots.sharpa_hand import SharpaRecoveryHand


def hand_at(position, *, velocity=None, stamp_ns=10_000_000_000):
    hand = SharpaRecoveryHand(
        "left_hand",
        sharpa("left"),
        "/test/state",
        "/test/command",
        hold_tolerance=0.01,
        recovery_step_rad=0.03,
        max_state_age_s=0.3,
    )
    hand.errors, hand.commands = [], []
    hand._fault = hand.errors.append
    hand._ros = NS(
        clock=NS(now_ns=lambda: 10_010_000_000),
        node=NS(
            get_clock=lambda: NS(now=lambda: NS(to_msg=lambda: NS())),
            create_timer=lambda period, callback: NS(cancel=lambda: None),
        ),
    )
    hand.codec = NS(
        **{
            name: getattr(hand.codec, name)
            for name in ("joints", "lower", "upper", "decode", "unit")
        },
        encode=lambda values, stamp: np.array(values),
    )
    hand._publisher = NS(publish=hand.commands.append)
    update(hand, position, velocity=velocity, stamp_ns=stamp_ns)
    return hand


def update(hand, position, *, velocity=None, stamp_ns=10_000_000_000):
    message = JointState(
        name=list(sharpa("left").wire),
        position=np.asarray(position, dtype=float).tolist(),
        velocity=np.zeros(22).tolist() if velocity is None else list(velocity),
    )
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp_ns, 10**9)
    hand._on_state(message)


@pytest.mark.parametrize("side", [-1, 1])
def test_recovery_projects_only_outside_joint_and_is_consumed_once(side):
    codec = sharpa("left")
    measured = np.zeros(22)
    measured[1] = (codec.lower[1] if side < 0 else codec.upper[1]) + side * 0.012334
    hand = hand_at(measured)
    expected = measured.copy()
    expected[1] = (codec.lower[1] + 0.01) if side < 0 else (codec.upper[1] - 0.01)
    np.testing.assert_allclose(hand._hold_target(), expected)
    assert not hand.commands
    hand.hold()
    np.testing.assert_allclose(hand.commands[0], expected)
    assert hand.recovery_report["max_correction_rad"] == pytest.approx(0.022334)
    assert not hand.recovery_report["confirmed"]
    assert np.all(hand._bounds.tolerance == 0.01)
    with pytest.raises(ValueError, match="outside bounds"):
        hand.hold()
    assert len(hand.commands) == 1


@pytest.mark.parametrize("case", ["large", "moving", "stale", "invalid"])
def test_recovery_rejects_unverified_or_large_correction_without_command(case):
    measured = np.zeros(22)
    measured[1] = -0.361434
    velocity = np.zeros(22)
    stamp = 10_000_000_000
    if case == "large":
        measured[1] = -0.4
    elif case == "moving":
        velocity[1] = 0.03
    elif case == "stale":
        stamp -= 10**9
    else:
        measured[1] = np.nan
    hand = hand_at(measured, velocity=velocity, stamp_ns=stamp)
    with pytest.raises(ValueError):
        hand.hold()
    assert not hand.commands


def test_recovery_needs_two_fresh_still_samples_inside_hard_bounds():
    measured = np.zeros(22)
    measured[1] = -0.361434
    hand = hand_at(measured)
    hand.hold()
    with pytest.raises(TimeoutError, match="not confirmed in bounds"):
        hand.confirm_hold(10_000_000_000, time.monotonic() + 0.025)
    assert not hand.recovery_report["confirmed"]
    target = hand.commands[0]

    def feedback():
        time.sleep(0.01)
        update(hand, target, stamp_ns=10_001_000_000)
        time.sleep(0.01)
        update(hand, target, stamp_ns=10_002_000_000)

    worker = threading.Thread(target=feedback)
    worker.start()
    try:
        hand.confirm_hold(10_001_000_000, time.monotonic() + 0.2)
    finally:
        worker.join()
    assert hand.recovery_report["confirmed"]


def test_recovery_does_not_change_existing_in_bounds_hold():
    measured = np.zeros(22)
    hand = hand_at(measured)
    hand.hold()
    np.testing.assert_array_equal(hand.commands[0], measured)
    assert hand.recovery_report is None


def test_recovery_stream_stops_at_its_deadline_without_more_commands():
    measured = np.zeros(22)
    measured[1] = -0.361434
    hand = hand_at(measured)
    hand.hold()
    hand._refresh_recovery_target()
    assert len(hand.commands) == 2
    hand._recovery_deadline = time.monotonic() - 1
    hand._refresh_recovery_target()
    hand._refresh_recovery_target()
    assert len(hand.commands) == 2
    assert hand._recovery_timer is None
    assert "window expired" in hand._recovery_error


def test_recovery_stream_stops_on_stale_feedback():
    measured = np.zeros(22)
    measured[1] = -0.361434
    hand = hand_at(measured)
    hand.hold()
    hand._ros.clock.now_ns = lambda: 11_000_000_000
    hand._refresh_recovery_target()
    assert len(hand.commands) == 1
    assert hand._recovery_timer is None and "stale" in hand._recovery_error


@pytest.mark.parametrize("converges", [True, False])
def test_slow_recovery_keeps_native_driver_watchdog_fed_until_confirmation(
    tmp_path, monkeypatch, converges
):
    from pathlib import Path
    import uuid

    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from litchi_hardware.core.types import HandSide
    from sharpa_driver import node as driver_module
    from inspect_robots.errors import EmbodimentFault
    from inspect_robots.scene import Scene
    from lia_robots.robots.franka_single_sharpa import franka_single_sharpa

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_streaming_arm import StreamingStation, until

    class SlowHand:
        def __init__(self):
            self.initial = np.zeros(22)
            self.initial[1] = -0.361434
            self.position = self.initial.copy()
            self.target = None
            self.started = None
            self.enabled = True
            self.stops = self.resumes = 0
            self.commands = []

        def connect(self):
            pass

        def disconnect(self):
            pass

        def stop(self):
            self.enabled = False
            self.stops += 1
            self.position = self.initial.copy()

        def resume(self):
            self.enabled = True
            self.resumes += 1
            self.target = self.started = None
            time.sleep(0.08)

        def send_action(self, action):
            target = np.asarray(action.features["joint_position"])
            if self.target is None or not np.array_equal(target, self.target):
                self.target = target.copy()
                self.started = time.monotonic()
            self.commands.append((time.monotonic(), target.copy()))

        def read_joint_state(self):
            velocity = np.zeros(22)
            if self.enabled and self.started is not None:
                duration = 0.8
                phase = min(1.0, (time.monotonic() - self.started) / duration)
                goal = self.target.copy()
                if not converges:
                    goal[1] -= 0.02
                self.position = self.initial + (goal - self.initial) * (
                    0.5 - 0.5 * np.cos(np.pi * phase)
                )
                velocity = (
                    (goal - self.initial)
                    * np.pi
                    / (2 * duration)
                    * np.sin(np.pi * phase)
                )
            return NS(
                names=sharpa("left").wire,
                position=self.position,
                velocity=velocity,
                effort=np.zeros(22),
            )

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    ns = "/sharpa_watchdog_test_" + uuid.uuid4().hex[:8]
    slow = SlowHand()
    monkeypatch.setattr(driver_module, "create_hand", lambda *a, **k: slow)
    rclpy.init(
        args=[
            "--ros-args",
            "-r",
            "__ns:=" + ns,
            "-p",
            "use_fake_hardware:=true",
            "-p",
            "publish_tactile:=false",
            "-p",
            "command_topic:=" + ns + "/hand/command",
            "-p",
            "state_topic:=" + ns + "/hand/state",
            "-p",
            "stop_on_command_timeout_s:=0.5",
        ]
    )
    driver = driver_module.SharpaDriverNode()
    driver._has_received_command[HandSide.LEFT] = True
    driver._last_command_at[HandSide.LEFT] = time.monotonic() - 1
    driver._publish_state()
    executor = MultiThreadedExecutor()
    executor.add_node(driver)
    worker = threading.Thread(target=executor.spin, daemon=True)
    worker.start()
    arm = StreamingStation(ns)
    body = franka_single_sharpa(
        robot_id="test",
        device_id=ns,
        hand_device_id=ns + "/hand",
        recover_hand=True,
        cameras={},
        startup_timeout_s=3,
        left_arm=dict(
            state_topic=ns + "/state",
            action=ns + "/left_arm_controller/follow_joint_trajectory",
            max_velocity=1.0,
        ),
        left_hand=dict(
            state_topic=ns + "/hand/state", command_topic=ns + "/hand/command"
        ),
    )
    confirm_arm = body._groups[0].arm.confirm_hold

    def delayed_arm_confirmation(since_ns, deadline):
        time.sleep(0.65)
        confirm_arm(since_ns, deadline)

    body._groups[0].arm.confirm_hold = delayed_arm_confirmation
    try:
        if converges:
            observation = body.reset(Scene("test", "test"))
            assert observation.state["joint_pos"][8] >= sharpa("left").lower[1]
            assert slow.resumes == 1 and slow.stops == 1
            assert body._groups[0].hand.recovery_report["confirmed"]
        else:
            with pytest.raises(
                EmbodimentFault, match="not confirmed in bounds"
            ) as error:
                body.reset(Scene("test", "test"))
            assert "command_count" in str(error.value) and "outside_joints" in str(
                error.value
            )
        assert len(slow.commands) >= 15
        assert all(
            np.array_equal(target, slow.commands[0][1]) for _, target in slow.commands
        )
        body._groups[0].arm.confirm_hold = confirm_arm
        count = len(slow.commands)
        time.sleep(0.15)
        assert len(slow.commands) == count
        try:
            body.close()
        except EmbodimentFault:
            assert not converges
        until(lambda: driver._timeout_stopped[HandSide.LEFT], timeout=1.2)
        assert not slow.enabled
    finally:
        body._disconnect()
        arm.close()
        executor.shutdown(timeout_sec=2)
        worker.join(2)
        driver.destroy_node()
        rclpy.shutdown()

import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
import rclpy
from sensor_msgs.msg import JointState

from litchi_hardware.core.types import DeviceAction, HandSide
from litchi_hardware.hardware.sharpa import SharpaConfig
from sharpa_driver.node import SharpaDriverNode
from sharpa_driver.recovery import RecoverableSdkHand


class Wave:
    def __init__(self):
        self.enabled = False
        self.position = [0.0] * 22
        self.target = [0.8] * 22
        self.calls = []
        self.reject_enable = False
        self.ack_enable = True
        self.reject_target = None

    def get_states(self):
        return NS(angles=self.position, velocities=[0.0] * 22, torques=[0.0] * 22)

    def get_enable_state(self):
        return NS(code=0), self.enabled and self.ack_enable

    def set_enable_state(self, enabled):
        self.calls.append(("enable", enabled))
        if enabled and self.reject_enable:
            return NS(code=1, message="enable rejected")
        self.enabled = enabled
        if enabled:
            self.position = list(self.target)
        return NS(code=0)

    def set_joint_position(self, positions, interpolate):
        self.calls.append(("target", list(positions)))
        if self.reject_target is not None and list(positions) == self.reject_target:
            return NS(code=1, message="target rejected")
        self.target = list(positions)
        if self.enabled:
            self.position = list(positions)
        return NS(code=0)


def sdk_hand():
    hand = RecoverableSdkHand(SharpaConfig(name="test", side=HandSide.LEFT))
    hand._lifecycle.begin_connect()
    hand._lifecycle.connected()
    hand._wave = Wave()
    return hand


def test_sdk_resume_replaces_old_goal_before_enabling_and_confirms_readback():
    hand = sdk_hand()
    hand.resume()
    assert hand._wave.calls[:2] == [("target", [0.0] * 22), ("enable", True)]
    assert hand._wave.position == [0.0] * 22
    hand.send_action(DeviceAction({"joint_position": [0.1] * 22}))
    assert hand._wave.position == [0.1] * 22


def test_initial_enable_also_seeds_pose_before_hal_connection_completes():
    hand = RecoverableSdkHand(SharpaConfig(name="test", side=HandSide.LEFT))
    hand._wave = Wave()
    hand._wave.position = [0.03] * 22
    hand._ensure_enabled()
    assert hand._wave.calls[:2] == [("target", [0.03] * 22), ("enable", True)]
    assert hand._wave.position == [0.03] * 22


@pytest.fixture
def driver():
    rclpy.init(
        args=[
            "--ros-args",
            "-r",
            "__ns:=/sharpa_recovery_test",
            "-p",
            "use_fake_hardware:=true",
            "-p",
            "publish_tactile:=false",
            "-p",
            "command_topic:=/sharpa_recovery_test/command",
            "-p",
            "state_topic:=/sharpa_recovery_test/state",
            "-p",
            "stop_on_command_timeout_s:=0.5",
        ]
    )
    node = SharpaDriverNode()
    try:
        yield node
    finally:
        node.destroy_node()
        rclpy.shutdown()


def command(node, target, stamp=True):
    msg = JointState(position=[target] * 22)
    if stamp:
        msg.header.stamp = node.get_clock().now().to_msg()
    node._on_command(HandSide.LEFT, msg)


def expire(node):
    node._last_command_at[HandSide.LEFT] = time.monotonic() - 1
    node._publish_state()
    assert node._timeout_stopped[HandSide.LEFT]


def test_watchdog_recovers_twice_without_reconnect_and_stops_again(driver):
    side = HandSide.LEFT
    hand = driver._hands[side]
    command(driver, 0.05)
    for target in (0.1, 0.15):
        expire(driver)
        assert hand._stopped
        command(driver, target)
        assert not driver._timeout_stopped[side] and not hand._stopped
        np.testing.assert_allclose(hand.read_joint_state().position, target)
        assert driver._hands[side] is hand
    expire(driver)
    assert hand._stopped


@pytest.mark.parametrize("target,stamp", [(float("nan"), True), (0.1, False)])
def test_invalid_or_unstamped_commands_cannot_reenable_stopped_hand(
    driver, target, stamp
):
    side = HandSide.LEFT
    command(driver, 0.05)
    expire(driver)
    command(driver, target, stamp)
    assert driver._timeout_stopped[side] and driver._hands[side]._stopped


def test_commands_queued_before_stop_cannot_resume(driver):
    side = HandSide.LEFT
    old = JointState(position=[0.1] * 22)
    old.header.stamp = driver.get_clock().now().to_msg()
    command(driver, 0.05)
    expire(driver)
    driver._on_command(side, old)
    assert driver._timeout_stopped[side] and driver._hands[side]._stopped


def test_delayed_old_command_cannot_replace_new_target_after_resume(driver):
    side = HandSide.LEFT
    old = JointState(position=[0.2] * 22)
    old.header.stamp = driver.get_clock().now().to_msg()
    command(driver, 0.05)
    expire(driver)
    command(driver, 0.1)
    driver._on_command(side, old)
    np.testing.assert_allclose(driver._hands[side].read_joint_state().position, 0.1)
    assert not driver._timeout_stopped[side]


@pytest.mark.parametrize("failure", ["enable", "readback", "new_target"])
def test_failed_enable_stays_disabled_and_reports_rejection(driver, failure):
    side = HandSide.LEFT
    command(driver, 0.05)
    expire(driver)
    hand = sdk_hand()
    hand._wave.reject_enable = failure == "enable"
    hand._wave.ack_enable = failure != "readback"
    hand._wave.reject_target = [0.1] * 22 if failure == "new_target" else None
    original = driver._hands[side]
    driver._hands[side] = hand
    try:
        command(driver, 0.1)
        assert driver._timeout_stopped[side] and not hand._wave.enabled
        if failure != "new_target":
            assert not any(
                name == "target" and value == [0.1] * 22
                for name, value in hand._wave.calls
            )
    finally:
        driver._hands[side] = original


def test_ros_commands_resume_after_actual_watchdog_expiry(driver):
    side = HandSide.LEFT
    publisher = driver.create_publisher(JointState, "/sharpa_recovery_test/command", 10)

    def until(predicate):
        deadline = time.monotonic() + 3
        while not predicate():
            assert time.monotonic() < deadline
            rclpy.spin_once(driver, timeout_sec=0.02)

    def publish(target):
        message = JointState(position=[target] * 22)
        message.header.stamp = driver.get_clock().now().to_msg()
        publisher.publish(message)

    until(lambda: publisher.get_subscription_count() > 0)
    publish(0.05)
    until(lambda: driver._has_received_command[side])
    until(lambda: driver._timeout_stopped[side])
    assert driver._hands[side]._stopped
    publish(0.1)
    until(lambda: not driver._timeout_stopped[side])
    np.testing.assert_allclose(driver._hands[side].read_joint_state().position, 0.1)
    until(lambda: driver._timeout_stopped[side])
    assert driver._hands[side]._stopped

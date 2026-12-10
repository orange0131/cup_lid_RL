from types import SimpleNamespace
import time

import pytest

from lia_sim.control import SceneControl


def clock(ns):
    sec, nanosec = divmod(ns, 10**9)
    return SimpleNamespace(clock=SimpleNamespace(sec=sec, nanosec=nanosec))


def test_reset_ack_is_not_clock_restart_and_old_inflight_clock_is_rejected():
    control = SceneControl(timeout_s=0.2)
    received = []
    samples = iter((990_000_000, 1_020_000_000, 0))

    def spin(*, timeout_sec):
        stamp = next(samples)
        received.append(stamp)
        control._receive_clock(clock(stamp))

    control.executor = SimpleNamespace(spin_once=spin)
    control.reset = lambda: "ACK"
    assert control.reset_and_wait(clock_before_ns=1_000_000_000) == "ACK"
    assert received == [990_000_000, 1_020_000_000, 0]
    assert control._clock_epoch == 1


def test_reset_without_clock_restart_expires_by_wall_time():
    control = SceneControl(timeout_s=0.01)
    control.reset = lambda: "ACK"
    control.executor = SimpleNamespace(
        spin_once=lambda timeout_sec: time.sleep(timeout_sec)
    )
    before = time.monotonic()
    with pytest.raises(TimeoutError, match="source clock"):
        control.reset_and_wait(clock_before_ns=1_000_000_000)
    assert time.monotonic() - before < 0.1


def test_cancelled_scene_request_is_fenced_before_ros_dispatch():
    from lia_robots.core.control import CommandScope, command_guard
    from inspect_robots.errors import SafetyAbort

    sent = []
    scope = CommandScope()
    client = SimpleNamespace(
        wait_for_service=lambda timeout_sec: (scope.cancel(), True)[1],
        call_async=lambda request: sent.append(request),
    )
    control = SceneControl(dispatch_guard=command_guard)
    control.node = object()
    control.clients["/reset_simulation"] = client
    with scope.activate(), pytest.raises(SafetyAbort):
        control._call(object, "/reset_simulation", object())
    assert sent == []


@pytest.mark.parametrize("phase", ["discovery", "response", "clock"])
def test_scene_waits_can_be_cancelled_without_waiting_for_timeout(phase):
    from lia_robots.core.control import CommandScope, command_guard
    from inspect_robots.errors import SafetyAbort
    from concurrent.futures import Future

    scope = CommandScope()
    control = SceneControl(timeout_s=30, dispatch_guard=command_guard)
    future = Future()
    removed = []
    client = SimpleNamespace(
        wait_for_service=lambda timeout_sec: True,
        call_async=lambda request: future,
        remove_pending_request=removed.append,
    )
    control.node = object()
    control.clients["/reset_simulation"] = client
    control.executor = SimpleNamespace(spin_once=lambda timeout_sec: scope.cancel())
    if phase == "discovery":
        client.wait_for_service = lambda timeout_sec: (scope.cancel(), False)[1]
    control.reset = lambda: "ACK"
    started = time.monotonic()
    with scope.activate(), pytest.raises(SafetyAbort):
        if phase == "clock":
            control.reset_and_wait(clock_before_ns=1_000_000_000)
        else:
            control._call(object, "/reset_simulation", object())
    assert time.monotonic() - started < 0.1
    if phase == "response":
        assert future.cancelled() and removed == [future]

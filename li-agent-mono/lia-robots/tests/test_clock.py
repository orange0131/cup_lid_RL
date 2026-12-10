import time

import pytest

from lia_robots.core.clock import MonotonicClock, Pacer

MS = 1_000_000


class SteppedClock:
    """Simulation time that advances only when waited on, unless a jump is pending."""

    id = "stepped"

    def __init__(self):
        self.now = 0
        self.jump_to = None

    def now_ns(self):
        return self.now

    def wait_until(self, time_ns, *, timeout_s):
        if self.jump_to is not None:
            self.now, self.jump_to = self.jump_to, None
            return False
        self.now = max(self.now, time_ns)
        return True


def test_pacer_ends_each_period():
    clock = SteppedClock()
    pacer = Pacer(clock, 10)
    pacer.wait()
    assert clock.now == 100 * MS
    pacer.wait()
    assert clock.now == 200 * MS


def test_pacer_skips_missed_periods():
    clock = SteppedClock()
    pacer = Pacer(clock, 10)
    pacer.wait()
    clock.now += 350 * MS
    pacer.wait()
    assert clock.now == 450 * MS
    pacer.wait()
    assert clock.now == 500 * MS


def test_pacer_restarts_rhythm_after_jump():
    clock = SteppedClock()
    pacer = Pacer(clock, 10)
    pacer.wait()
    clock.jump_to = 5 * MS
    pacer.wait()
    assert clock.now == 5 * MS
    pacer.wait()
    assert clock.now == 105 * MS


def test_pacer_restart_starts_a_new_rhythm():
    clock = SteppedClock()
    pacer = Pacer(clock, 10)
    pacer.wait()
    clock.now = 1000 * MS
    pacer.restart()
    pacer.wait()
    assert clock.now == 1100 * MS


def test_monotonic_clock_reaches_target():
    clock = MonotonicClock()
    target = clock.now_ns() + 20 * MS
    assert clock.wait_until(target, timeout_s=1.0)
    assert clock.now_ns() >= target


def test_monotonic_clock_refuses_unreachable_target_at_once():
    clock = MonotonicClock()
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        clock.wait_until(clock.now_ns() + 10_000 * MS, timeout_s=0.1)
    assert time.monotonic() - started < 0.05

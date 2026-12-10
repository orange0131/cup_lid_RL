"""A monotonic Clock for embodiments without a ROS clock, and the Pacer that keeps steps on a clock's rhythm."""

from __future__ import annotations

import time

from .embodiment import Clock


class MonotonicClock:
    id = "monotonic"

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def wait_until(self, time_ns: int, *, timeout_s: float) -> bool:
        remaining_s = (time_ns - self.now_ns()) / 1e9
        if remaining_s > timeout_s:
            raise TimeoutError(
                f"monotonic clock cannot reach {time_ns} ns within {timeout_s} s"
            )
        if remaining_s > 0:
            time.sleep(remaining_s)
        return True


class Pacer:
    """Ends each control period on `clock`: an overrun skips the periods it missed, and a jump restarts the rhythm."""

    def __init__(self, clock: Clock, hz: float, *, timeout_s: float = 5.0):
        if not hz > 0:
            raise ValueError("hz must be positive")
        self._clock = clock
        self._period_ns = round(1e9 / hz)
        self._timeout_s = timeout_s
        self._next_ns: int | None = None

    def restart(self) -> None:
        self._next_ns = None

    def wait(self) -> None:
        if self._next_ns is None:
            self._next_ns = self._clock.now_ns() + self._period_ns
        if not self._clock.wait_until(self._next_ns, timeout_s=self._timeout_s):
            self._next_ns = self._clock.now_ns() + self._period_ns
            return
        missed = (self._clock.now_ns() - self._next_ns) // self._period_ns
        self._next_ns += (missed + 1) * self._period_ns

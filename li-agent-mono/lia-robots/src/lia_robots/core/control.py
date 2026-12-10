"""Cancellation fences the command dispatch section, without holding a lock during pacing."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import threading

from inspect_robots.errors import SafetyAbort

_CURRENT = ContextVar("lia_command_scope", default=None)


class CommandScope:
    def __init__(self):
        self._lock = threading.RLock()
        self._cancelled = False

    @contextmanager
    def activate(self):
        token = _CURRENT.set(self)
        try:
            yield
        finally:
            _CURRENT.reset(token)

    @contextmanager
    def dispatch(self):
        with self._lock:
            if self._cancelled:
                raise SafetyAbort("control call was cancelled before dispatch")
            yield

    def cancel(self):
        with self._lock:
            self._cancelled = True


def command_guard():
    scope = _CURRENT.get()
    return nullcontext() if scope is None else scope.dispatch()

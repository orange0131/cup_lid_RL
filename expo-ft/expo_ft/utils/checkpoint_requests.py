"""Checkpoint requests serviced by the thread that owns the learner state."""

from dataclasses import dataclass, field
import logging
import threading
import time


@dataclass
class _Request:
    step: int
    submitted: float = field(default_factory=time.monotonic)
    done: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None
    running: bool = False


class CheckpointRequests:
    def __init__(self, condition):
        self.condition = condition
        self.pending = None
        self.closed = False

    def save(self, step, *, timeout=600):
        request = _Request(step)
        with self.condition:
            if self.closed:
                raise RuntimeError("checkpoint worker is closed")
            if self.pending is not None:
                raise RuntimeError("another checkpoint request is still outstanding")
            self.pending = request
            self.condition.notify_all()
        if not request.done.wait(timeout):
            with self.condition:
                # A timed-out request must never acknowledge a later request.
                if self.pending is request and not request.running:
                    self.pending = None
            raise TimeoutError(f"checkpoint {step} did not finish within {timeout}s")
        if request.error is not None:
            raise RuntimeError(f"checkpoint {step} failed") from request.error

    def service(self, save):
        with self.condition:
            request = self.pending
            if request is None or request.running:
                return
            request.running = True
        started = time.monotonic()
        logging.info("Checkpoint %d: worker queue wait %.3fs", request.step, started - request.submitted)
        try:
            save(request.step)
        except BaseException as error:
            request.error = error
            logging.exception("Checkpoint %d failed", request.step)
        finally:
            with self.condition:
                if self.pending is request:
                    self.pending = None
                request.done.set()
            logging.info("Checkpoint %d: save/commit %.3fs, success=%s", request.step,
                         time.monotonic() - started, request.error is None)

    def close(self):
        with self.condition:
            self.closed = True
            if self.pending is not None and not self.pending.running:
                self.pending.error = RuntimeError("checkpoint worker stopped")
                self.pending.done.set()
                self.pending = None
            self.condition.notify_all()


def wait_with_checkpoints(condition, blocked, stopped, checkpoints, save):
    """Keep servicing saves while paused or waiting for the actor to take a cache."""
    while True:
        checkpoints.service(save)
        with condition:
            if stopped() or not blocked():
                return
            condition.wait(timeout=0.05)

"""Non-waiting snapshot submission to an isolated recording process."""

from collections.abc import Mapping
import math
import mmap
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import threading
import tempfile
import time

import numpy as np

import pickle
from ._snapshot import copy_into, prepare
from .types import Record


class RecordingError(RuntimeError):
    pass


def _worker_command(connection, memory, capacity, owner):
    return [
        sys.executable,
        "-m",
        "lia_workbench.record._worker",
        str(connection),
        str(memory),
        str(capacity),
        str(owner),
    ]


class Recorder:
    """Copy bounded snapshots without waiting for the consumer; drain only on close()."""

    def __init__(
        self,
        path,
        *,
        metadata=None,
        max_pending_bytes=64 * 1024**2,
        max_record_bytes=8 * 1024**2,
        max_pending_records=256,
        close_timeout_s=5.0,
        preview_dir=None,
    ):
        for name, value in [
            ("max_pending_bytes", max_pending_bytes),
            ("max_record_bytes", max_record_bytes),
            ("max_pending_records", max_pending_records),
        ]:
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(close_timeout_s) or close_timeout_s <= 0:
            raise ValueError("close_timeout_s must be finite and positive")
        metadata = {} if metadata is None else metadata
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        self.path = Path(path)
        if self.path.name.endswith(".partial"):
            raise ValueError(".partial is reserved for unfinished recordings")
        self.partial_path = self.path.with_name(self.path.name + ".partial")
        for target in (self.path, self.partial_path):
            if target.exists():
                raise FileExistsError(target)
        config = self._packet(
            {
                "path": str(self.path),
                "metadata": dict(metadata),
                "preview_dir": None if preview_dir is None else str(preview_dir),
            }
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._pid = os.getpid()
        self._lock, self._close_lock = threading.Lock(), threading.Lock()
        self._capacity, self._record_limit, self._record_count_limit = (
            max_pending_bytes,
            max_record_bytes,
            max_pending_records,
        )
        self._close_timeout_s = close_timeout_s
        self._head = self._tail = self._pending_count = self._count = 0
        self._closing = self._closed = self._finished = self._close_sent = False
        self._error = self._worker_error = None
        self._completion = None
        self._process = self._arena = self._connection = None
        backing = tempfile.TemporaryFile(prefix="lia-recording-", dir="/dev/shm")
        memory = backing.fileno()
        child = None
        try:
            os.posix_fallocate(memory, 0, max_pending_bytes)
            self._arena = mmap.mmap(memory, max_pending_bytes)
            np.ndarray((max_pending_bytes,), dtype=np.uint8, buffer=self._arena).fill(0)
            self._connection, child = socket.socketpair(
                socket.AF_UNIX, socket.SOCK_SEQPACKET
            )
            self._process = subprocess.Popen(
                _worker_command(child.fileno(), memory, max_pending_bytes, self._pid),
                pass_fds=(child.fileno(), memory),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            )
            child.close()
            self._connection.settimeout(10.0)
            self._connection.send(config)
            response = pickle.loads(self._connection.recv(64 * 1024))
            if response.get("kind") != "ready":
                if response.get("type") == "FileExistsError":
                    raise FileExistsError(response["message"])
                raise RecordingError(
                    response.get("message", "recording worker did not start")
                )
            self._connection.setblocking(False)
        except BaseException:
            self._terminate()
            self._release()
            raise
        finally:
            if child is not None:
                child.close()
            backing.close()

    @staticmethod
    def _packet(value):
        packet = pickle.dumps(value)
        if len(packet) > 64 * 1024:
            raise ValueError("recording control metadata exceeds 64 KiB")
        return packet

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError("a Recorder cannot be used from another process")

    def _raise_error(self):
        if self._error is not None:
            raise RecordingError(f"recording incomplete: {self._error}")

    def _fail(self, error):
        self._error = self._error or str(error)
        self._raise_error()

    def _drain(self):
        for _ in range(self._record_count_limit + 2):
            try:
                packet = self._connection.recv(64 * 1024)
            except BlockingIOError:
                return
            if not packet:
                if not self._finished:
                    self._worker_error = "recording worker closed its channel"
                    self._error = self._error or self._worker_error
                return
            message = pickle.loads(packet)
            if message["kind"] == "written":
                self._tail = message["end"]
                self._pending_count -= 1
            elif message["kind"] == "closed":
                self._finished = True
                return
            else:
                self._worker_error = message.get("message", "recording worker failed")
                self._error = self._error or self._worker_error
                return

    def log(self, data, *, step=None, timestamp_ns=None, clock_id=None, metadata=None):
        self._check_process()
        if not self._lock.acquire(blocking=False):
            self._fail("concurrent recording submission")
        if self._closing:
            self._lock.release()
            raise RecordingError("recorder is closed")
        try:
            self._raise_error()
            self._drain()
            if self._process.poll() is not None:
                self._error = (
                    self._error
                    or f"recording worker exited ({self._process.returncode})"
                )
            self._raise_error()
            record = Record(
                data,
                self._count,
                time.time_ns(),
                step,
                timestamp_ns,
                clock_id,
                {} if metadata is None else metadata,
            )
            snapshot = prepare(record, self._record_limit)
            size = snapshot[2]
            start = self._head
            if size > self._capacity - start % self._capacity:
                start += self._capacity - start % self._capacity
            if not self._pending_count:
                self._tail = start
            end = start + size
            if (
                end - self._tail > self._capacity
                or self._pending_count >= self._record_count_limit
            ):
                raise BufferError("pending records exceed recording capacity")
            copy_into(snapshot, self._arena, start % self._capacity)
            self._connection.send(
                self._packet({"kind": "record", "start": start, "end": end})
            )
            self._head = end
            self._pending_count += 1
            self._count += 1
        except Exception as error:
            self._fail(error)
        finally:
            self._lock.release()

    def _terminate(self):
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
            try:
                self._process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass

    def _release(self):
        if self._connection is not None:
            self._connection.close()
        if self._arena is not None:
            self._arena.close()

    def close(self, *, metadata=None):
        self._check_process()
        with self._close_lock:
            if self._closed:
                self._raise_error()
                return
            with self._lock:
                self._closing = True
                if self._completion is None:
                    try:
                        completion = {} if metadata is None else metadata
                        if not isinstance(completion, Mapping):
                            raise TypeError("completion metadata must be a mapping")
                        self._completion = self._packet(
                            {
                                "kind": "close",
                                "metadata": dict(completion),
                                "failed": self._error is not None,
                            }
                        )
                    except Exception as error:
                        self._error = self._error or str(error)
                        self._completion = self._packet(
                            {"kind": "close", "metadata": {}, "failed": True}
                        )
            deadline = time.monotonic() + self._close_timeout_s
            try:
                while not self._finished:
                    self._drain()
                    if self._worker_error:
                        self._raise_error()
                    if self._finished:
                        break
                    if self._process.poll() is not None:
                        raise RecordingError(
                            f"recording worker exited ({self._process.returncode})"
                        )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("recording close timed out")
                    if not self._close_sent:
                        try:
                            self._connection.send(self._completion)
                            self._close_sent = True
                        except BlockingIOError:
                            pass
                    select.select(
                        [self._connection],
                        [] if self._close_sent else [self._connection],
                        [],
                        min(0.05, remaining),
                    )
                self._process.wait(timeout=max(0.001, deadline - time.monotonic()))
                if self._process.returncode != 0:
                    raise RecordingError(
                        f"recording worker exited ({self._process.returncode})"
                    )
            except Exception as error:
                self._error = self._error or str(error)
                self._terminate()
            else:
                self._closed = True
            if self._process.poll() is not None:
                self._closed = True
                self._release()
            self._raise_error()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

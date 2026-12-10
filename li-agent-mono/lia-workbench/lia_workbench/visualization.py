"""Bounded, disposable Rerun preview, isolated from the persistent writer."""

import json
import mmap
import os
from pathlib import Path
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

from .record._snapshot import prepare, copy_into, read
from ._live import atomic_json, is_alive, process_identity, read_json

SLOTS = 4
SLOT_BYTES = 8 * 1024**2
HEADER = 64
HISTORY_LIMIT = "128MiB"


def _preview_status(path, value):
    try:
        atomic_json(path, value)
    except OSError as error:
        print(f"Rerun preview status unavailable: {error}", file=sys.stderr, flush=True)


class Preview:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.path = self.directory / "visualization.json"
        self.submitted = self.dropped = self.processed = 0
        self._free = set(range(SLOTS))
        self._process = None
        self._connection = self._arena = None
        backing = None
        child = None
        try:
            backing = tempfile.TemporaryFile(prefix="lia-preview-", dir="/dev/shm")
            size = HEADER + SLOTS * SLOT_BYTES
            os.posix_fallocate(backing.fileno(), 0, size)
            self._arena = mmap.mmap(backing.fileno(), size)
            self._arena[:] = b"\0" * size
            self._connection, child = socket.socketpair(
                socket.AF_UNIX, socket.SOCK_SEQPACKET
            )
            with (self.directory / "visualization.log").open("ab") as log:
                self._process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "lia_workbench.visualization",
                        str(child.fileno()),
                        str(backing.fileno()),
                        str(os.getpid()),
                        str(self.directory),
                    ],
                    pass_fds=(child.fileno(), backing.fileno()),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                )
            child.close()
            self._connection.settimeout(8)
            if self._connection.recv(1) != b"R":
                raise RuntimeError("Rerun preview did not start")
            self._connection.setblocking(False)
        except Exception as error:
            self._terminate()
            try:
                previous = read_json(self.path)
            except (OSError, ValueError):
                previous = {}
            _preview_status(
                self.path,
                {
                    **previous,
                    "state": "failed",
                    "error": previous.get("error", str(error)),
                    "submitted": 0,
                    "dropped": 0,
                },
            )
            if self._connection is not None:
                self._connection.setblocking(False)
        finally:
            if child is not None:
                child.close()
            if backing is not None:
                backing.close()

    def _drain(self):
        if self._connection is None:
            return
        for _ in range(SLOTS):
            try:
                packet = self._connection.recv(4)
            except (BlockingIOError, ConnectionError):
                break
            if len(packet) != 4:
                break
            self._free.add(struct.unpack("I", packet)[0])
            self.processed += 1

    def submit(self, record):
        self.submitted += 1
        self._drain()
        if not self._free or self._process is None or self._process.poll() is not None:
            self.dropped += 1
        else:
            slot = min(self._free)
            start = HEADER + slot * SLOT_BYTES
            try:
                snapshot = prepare(record, SLOT_BYTES)
                copy_into(snapshot, self._arena, start)
                self._connection.send(struct.pack("II", slot, snapshot[2]))
                self._free.remove(slot)
            except (BlockingIOError, ConnectionError, ValueError):
                self.dropped += 1
        if self._arena is not None:
            struct.pack_into("QQ", self._arena, 0, self.submitted, self.dropped)

    def _terminate(self):
        if self._process is not None:
            try:
                os.killpg(self._process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self._process.wait(timeout=1)

    def close(self):
        if self._connection is not None:
            try:
                self._connection.send(b"C")
            except (OSError, BlockingIOError):
                pass
        if self._process is not None:
            try:
                self._process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
            self._terminate()
        self._drain()
        self.dropped += SLOTS - len(self._free)
        try:
            status = read_json(self.path)
        except (OSError, ValueError):
            status = {}
        _preview_status(
            self.path,
            {
                **status,
                "state": "failed" if status.get("state") == "failed" else "closed",
                "submitted": self.submitted,
                "dropped": self.dropped,
                "processed": self.processed,
            },
        )
        if self._connection is not None:
            self._connection.close()
        if self._arena is not None:
            self._arena.close()


def status(directory):
    value = read_json(Path(directory) / "visualization.json")
    if value.get("state") == "streaming" and not is_alive(value.get("process")):
        value = {**value, "state": "lost", "error": "preview process exited"}
    return value


class ReplayServer:
    """Serve finalized recordings lazily through the native Rerun catalog."""

    def __init__(self):
        self._server = None
        self._urls = {}
        self._lock = threading.Lock()

    def url(self, path, run_id):
        from rerun.server import Server

        with self._lock:
            stat = path.stat()
            key = (str(path), stat.st_mtime_ns, stat.st_size)
            if key in self._urls:
                return self._urls[key]
            if self._server is None:
                self._server = Server(host="127.0.0.1")
            dataset = self._server.client().create_dataset(
                f"{run_id}-{stat.st_mtime_ns}"
            )
            registered = dataset.register([path.as_uri()]).wait(timeout_secs=10)
            if len(registered.segment_ids) != 1:
                raise ValueError("review must contain exactly one recording")
            dataset.register_blueprint(path.as_uri())
            url = dataset.segment_url(
                registered.segment_ids[0], timeline="sequence", start=0
            )
            self._urls[key] = url
            return url

    def close(self):
        with self._lock:
            if self._server is not None:
                self._server.shutdown()
                self._server = None
            self._urls.clear()


def _proxy():
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lia_workbench.visualization",
            "--proxy",
            str(port),
            str(os.getpid()),
        ],
        stdin=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and process.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                return process, f"rerun+http://127.0.0.1:{port}/proxy"
        except OSError:
            time.sleep(0.02)
    process.kill()
    process.wait(timeout=1)
    raise RuntimeError("Rerun proxy did not become ready")


def _serve(connection, arena, owner, directory):
    import rerun as rr
    from .integrations.rerun import RecordMapper

    proxy = None
    recording = None
    current = {
        "state": "starting",
        "process": process_identity(),
        "processed": 0,
        "history_limit": HISTORY_LIMIT,
        "complete_history": False,
    }
    path = directory / "visualization.json"
    try:
        proxy, url = _proxy()
        recording = rr.RecordingStream(
            "lia-workbench", recording_id=directory.name.rsplit("-", 1)[-1]
        )
        recording.connect_grpc(url)
        mapper = RecordMapper(recording, preview=True)
        current.update(
            state="streaming", source_url=url, proxy_process=process_identity(proxy.pid)
        )
        _preview_status(path, current)
        connection.send(b"R")
        next_status = 0
        record = None
        while os.getppid() == owner:
            if proxy.poll() is not None:
                raise RuntimeError("Rerun proxy exited")
            if record is None and select.select([connection], [], [], 0.1)[0]:
                packet = connection.recv(8)
                if packet in (b"", b"C"):
                    break
                slot, length = struct.unpack("II", packet)
                start = HEADER + slot * SLOT_BYTES
                record = read(arena, start)
                mapper.log(record)
            if record is not None:
                try:
                    recording.flush(timeout_sec=2)
                except RuntimeError as error:
                    if str(error) != "Flush timed out - not all log messages were sent":
                        raise
                    current["backpressure"] = True
                else:
                    current["backpressure"] = False
                    current["processed"] += 1
                    current["last_sequence"] = record.sequence
                    record = None
                    connection.send(struct.pack("I", slot))
            if time.monotonic() >= next_status:
                current["submitted"], current["dropped"] = struct.unpack_from(
                    "QQ", arena, 0
                )
                _preview_status(path, current)
                next_status = time.monotonic() + 0.2
        mapper.finish()
        current["state"] = "closed"
    except Exception as error:
        print(f"Rerun preview failed: {error}", file=sys.stderr, flush=True)
        current.update(state="failed", error=str(error))
    finally:
        _preview_status(path, current)
        if proxy is not None:
            proxy.kill()
            proxy.wait(timeout=1)
        # The writer supervises teardown if a failed SDK sink cannot disconnect.
        if recording is not None:
            recording.disconnect()


def main():
    import ctypes
    from importlib.resources import files

    owner = int(sys.argv[3])
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not set preview parent-death signal")
    if os.getppid() != owner:
        return
    if sys.argv[1] == "--proxy":
        executable = str(files("rerun_cli") / "rerun")
        os.execv(
            executable,
            [
                executable,
                "--serve-grpc",
                "--bind",
                "127.0.0.1",
                "--port",
                sys.argv[2],
                "--server-memory-limit",
                HISTORY_LIMIT,
            ],
        )
    connection_fd, memory_fd, owner = map(int, sys.argv[1:4])
    with (
        socket.socket(fileno=connection_fd) as connection,
        mmap.mmap(memory_fd, HEADER + SLOTS * SLOT_BYTES) as arena,
    ):
        os.close(memory_fd)
        _serve(connection, arena, owner, Path(sys.argv[4]))


if __name__ == "__main__":
    main()

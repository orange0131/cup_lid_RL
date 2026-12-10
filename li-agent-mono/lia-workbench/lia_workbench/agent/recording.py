"""One bounded producer context for native robot and monitor records."""

from copy import deepcopy
import queue
import threading

from ..run import Run
from ..record._snapshot import prepare
from ..record.types import Record


class EventRecorder:
    def __init__(self, root, name, *, capacity=128):
        self.run = Run(
            project="robot-control",
            name=name,
            config={},
            directory=root,
            metadata={"producer": name},
            max_pending_bytes=16 * 1024**2,
            max_record_bytes=8 * 1024**2,
            max_pending_records=capacity,
            close_timeout_s=3.0,
            review=False,
        )
        self._queue = queue.Queue(capacity)
        self._error = None
        self._closed = False
        self._pending_bytes = 0
        self._submission = threading.Lock()
        self._thread = threading.Thread(
            target=self._write, daemon=True, name="robot-records"
        )
        self._thread.start()

    @property
    def id(self):
        return self.run.id

    def submit(self, event):
        with self._submission:
            self._submit(event)

    def _submit(self, event):
        if self._error:
            raise RuntimeError(f"recording failed: {self._error}")
        if self._closed:
            raise RuntimeError("recording closed")
        try:
            size = prepare(Record(event, 0, 0), 8 * 1024**2)[2]
            if self._pending_bytes + size > 16 * 1024**2:
                raise ValueError("producer byte capacity exhausted")
            self._queue.put_nowait((deepcopy(event), size))
            self._pending_bytes += size
        except queue.Full:
            self._error = "producer event capacity exhausted"
            raise RuntimeError(self._error) from None
        except (ValueError, TypeError) as error:
            self._error = str(error)
            raise RuntimeError(self._error) from error

    def _write(self):
        try:
            while True:
                try:
                    event, size = self._queue.get(timeout=0.5)
                except queue.Empty:
                    if self._closed:
                        break
                    event = {"event": "recording_health"}
                    size = 0
                if event is None:
                    break
                try:
                    self.run.log(event)
                finally:
                    with self._submission:
                        self._pending_bytes -= size
            self.run.finish(0 if self._error is None else 1)
        except BaseException as error:
            self._error = str(error)
            try:
                self.run.finish(1)
            except Exception:
                pass

    def status(self):
        return dict(
            recording_id=self.id,
            state="failed"
            if self._error
            else "closed"
            if self._closed and not self._thread.is_alive()
            else "recording",
            error=self._error,
            artifact_exists=self.run.path.exists(),
            durable_complete=self._closed
            and not self._thread.is_alive()
            and self._error is None
            and self.run.path.exists(),
            pending=self._queue.qsize(),
            pending_bytes=self._pending_bytes,
        )

    def artifacts(self):
        return [
            dict(
                recording_id=self.id,
                path=f"/api/monitor/recordings/{self.id}/records.rrd",
                available=self.run.path.exists(),
            )
        ]

    def artifact(self, identity):
        return dict(
            recording_id=identity,
            path=f"/api/monitor/recordings/{identity}/records.rrd",
            available=any(self.run.dir.parent.glob(f"run-*-{identity}/records.rrd")),
        )

    def close(self, timeout_s=4.0):
        with self._submission:
            self._closed = True
        self._thread.join(timeout_s)
        if self._thread.is_alive():
            self._error = self._error or "recording close timed out"
        return self.status()

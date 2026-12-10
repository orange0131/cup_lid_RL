"""Runtime text logs; cursors refer to byte offsets within a daemon lifetime."""

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import threading


class RuntimeLogs:
    def __init__(self, directory, *, secret=None):
        self._directory = Path(directory)
        self._secret = secret
        self._lock = threading.Lock()
        self._paths = {None: self._directory / "daemon.log"}
        self._paths[None].touch(mode=0o600)

    def robot_path(self, robot_id):
        with self._lock:
            if robot_id not in self._paths:
                path = self._directory / f"robot-{len(self._paths)}.log"
                path.touch(mode=0o600)
                self._paths[robot_id] = path
            return str(self._paths[robot_id])

    def redact(self, text):
        return text.replace(self._secret, "[redacted]") if self._secret else text

    def write(self, message):
        stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self._lock:
            with self._paths[None].open("a") as stream:
                stream.write(f"{stamp} {self.redact(message)}\n")

    def read(self, robot_id=None, *, tail=100, cursor=None):
        if type(tail) is not int or tail < 0:
            raise ValueError("tail must be a non-negative integer")
        if cursor is not None and (type(cursor) is not int or cursor < 0):
            raise ValueError("invalid log cursor")
        with self._lock:
            path = self._paths[robot_id]
        with path.open("rb") as stream:
            lines = deque(maxlen=tail if cursor is None else None)
            if cursor is not None:
                stream.seek(cursor)
            position = stream.tell()
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                lines.append(line)
                position += len(line)
        return {
            "lines": [
                self.redact(line.decode("utf-8", errors="replace").rstrip("\r\n"))
                for line in lines
            ],
            "cursor": position,
        }

"""JSON presentation and process identity for local run services."""

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import socket
import threading

import numpy as np


def present(value, *, depth=0):
    if depth > 12:
        return {"truncated": True}
    if isinstance(value, np.ndarray):
        result = {
            "type": "array",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
        }
        if value.size:
            if value.ndim in (2, 3) and (
                value.ndim == 2 or value.shape[-1] in (1, 3, 4)
            ):
                stride = max(1, math.ceil(max(value.shape[:2]) / 160))
                sample = value[::stride, ::stride]
                result["preview"] = present(sample.tolist(), depth=depth + 1)
                result["image"] = True
            else:
                result["preview"] = present(
                    value.reshape(-1)[:128].tolist(), depth=depth + 1
                )
        return result
    if isinstance(value, np.generic):
        return present(value.item(), depth=depth)
    if isinstance(value, Mapping):
        return {
            str(k): present(v, depth=depth + 1) for k, v in list(value.items())[:128]
        }
    if isinstance(value, (list, tuple)):
        return [present(v, depth=depth + 1) for v in value[:160]]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, bytes):
        return {"type": "bytes", "length": len(value)}
    if isinstance(value, str):
        return value[:8192]
    return value


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(
        path.name + f".{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def process_identity(pid=None):
    pid = pid or os.getpid()
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {
            "pid": pid,
            "start": fields[19],
            "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "host": socket.gethostname(),
        }
    except (OSError, IndexError):
        return None


def is_alive(identity):
    return (
        isinstance(identity, dict)
        and type(identity.get("pid")) is int
        and identity["pid"] > 0
        and process_identity(identity["pid"]) == identity
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

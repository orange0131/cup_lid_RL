"""Filter credentials before data enters recordings or monitor projections."""

import re
import json


_KEY = re.compile(
    r"(?:authorization|cookie|password|passwd|secret|token|api[_-]?key|credential)",
    re.I,
)
_BEARER = re.compile(r"\bBearer\s+[^\s\"'<>]+", re.I)
_URL = re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^/@\s]+:[^/@\s]+@", re.I)


def redact(value):
    if isinstance(value, dict):
        return {
            key: "[redacted]" if _KEY.search(str(key)) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        if value.lstrip().startswith(("{", "[")):
            try:
                return json.dumps(redact(json.loads(value)), ensure_ascii=False)
            except (ValueError, TypeError):
                pass
        return _URL.sub(r"\1[redacted]@", _BEARER.sub("Bearer [redacted]", value))
    return value

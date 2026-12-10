from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Record:
    """A logged snapshot; sequence orders writes independently of step and source clocks."""

    data: Mapping[str, Any]
    sequence: int
    recorded_at_ns: int
    step: int | None = None
    timestamp_ns: int | None = None
    clock_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def validate(record):
    if not isinstance(record.data, Mapping) or not isinstance(record.metadata, Mapping):
        raise TypeError("data and metadata must be mappings")
    if type(record.sequence) is not int or not 0 <= record.sequence < 2**63:
        raise ValueError("sequence must be a nonnegative int64 integer")
    if type(record.recorded_at_ns) is not int or not 0 <= record.recorded_at_ns < 2**63:
        raise ValueError("recorded_at_ns must be a nonnegative int64 integer")
    if record.step is not None and (
        type(record.step) is not int or not 0 <= record.step < 2**63
    ):
        raise ValueError("step must be a nonnegative int64 integer or None")
    if record.timestamp_ns is None:
        if record.clock_id is not None:
            raise ValueError("clock_id requires timestamp_ns")
    elif (
        type(record.timestamp_ns) is not int
        or not -(2**63) < record.timestamp_ns < 2**63
        or not isinstance(record.clock_id, str)
        or not record.clock_id.strip()
    ):
        raise ValueError(
            "timestamp_ns requires an int64 timeline value and a nonempty clock_id"
        )

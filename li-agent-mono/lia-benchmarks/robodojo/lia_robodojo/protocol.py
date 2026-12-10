"""Compatibility import for the shared bounded local-worker transport."""

from lia_workbench.transport.local import (
    VERSION,
    MAX_FRAME,
    ProtocolError,
    RemoteError,
    encode,
    decode,
    send,
    receive,
)

__all__ = [
    "VERSION",
    "MAX_FRAME",
    "ProtocolError",
    "RemoteError",
    "encode",
    "decode",
    "send",
    "receive",
]

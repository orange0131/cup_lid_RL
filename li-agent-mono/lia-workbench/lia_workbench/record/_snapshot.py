"""Bounded snapshots: small descriptors and raw payloads in shared memory."""

from collections.abc import Mapping
from dataclasses import fields
import struct

import msgpack
import numpy as np

from .types import validate
from .types import Record

HEADER_LIMIT = 64 * 1024


def prepare(record, limit):
    validate(record)
    payloads, size, nodes = [], 0, 0

    def payload(value, kind, description):
        nonlocal size
        length = value.nbytes if isinstance(value, np.ndarray) else len(value)
        offset, size = size, size + length
        if size > limit:
            raise ValueError("snapshot exceeds single record limit")
        payloads.append(value)
        return msgpack.ExtType(kind, msgpack.packb([offset, length, *description]))

    def visit(value, depth=0):
        nonlocal nodes
        nodes += 1
        if nodes > 4096 or depth > 32:
            raise ValueError("snapshot structure exceeds node or depth limit")
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biuf" or value.ndim > 32:
                raise ValueError(
                    "recording only supports numeric arrays of at most 32 dimensions"
                )
            return payload(value, 1, [value.dtype.str, list(value.shape)])
        if isinstance(value, np.generic):
            return visit(value.item(), depth + 1)
        if isinstance(value, bytes):
            return payload(value, 3, [])
        if isinstance(value, str):
            if len(value) > limit:
                raise ValueError("snapshot exceeds single record limit")
            return payload(value.encode("utf-8"), 4, []) if len(value) > 256 else value
        if isinstance(value, Mapping):
            result = {}
            for key, item in value.items():
                if not isinstance(key, str) or len(key) > 256:
                    raise ValueError(
                        "recording mappings require string keys of at most 256 characters"
                    )
                result[key] = visit(item, depth + 1)
            return result
        if isinstance(value, (list, tuple)):
            result = [visit(item, depth + 1) for item in value]
            return (
                msgpack.ExtType(2, msgpack.packb(result, use_bin_type=True))
                if isinstance(value, tuple)
                else result
            )
        if value is None or type(value) in (bool, int, float):
            return value
        raise TypeError(f"unsupported recording value: {type(value).__name__}")

    tree = visit({field.name: getattr(record, field.name) for field in fields(Record)})
    header = msgpack.packb(tree, use_bin_type=True)
    if len(header) > HEADER_LIMIT:
        raise ValueError("snapshot descriptor exceeds 64 KiB")
    length = 8 + len(header) + size
    if length > limit:
        raise ValueError("snapshot exceeds single record limit")
    return header, payloads, length


def copy_into(prepared, arena, offset):
    header, payloads, _ = prepared
    struct.pack_into("<Q", arena, offset, len(header))
    offset += 8
    arena[offset : offset + len(header)] = header
    offset += len(header)
    for value in payloads:
        if isinstance(value, np.ndarray):
            target = np.ndarray(
                value.shape, dtype=value.dtype, buffer=arena, offset=offset
            )
            np.copyto(target, value, casting="no")
            offset += value.nbytes
        else:
            arena[offset : offset + len(value)] = value
            offset += len(value)


def read(arena, offset):
    (length,) = struct.unpack_from("<Q", arena, offset)
    start = offset + 8 + length

    def extension(code, raw):
        value = msgpack.unpackb(raw, raw=False, ext_hook=extension)
        if code == 2:
            return tuple(value)
        position, size, *description = value
        position += start
        if code == 1:
            dtype, shape = description
            return np.ndarray(
                shape, dtype=np.dtype(dtype), buffer=arena, offset=position
            )
        data = arena[position : position + size]
        return data.decode("utf-8") if code == 4 else data

    values = msgpack.unpackb(arena[offset + 8 : start], raw=False, ext_hook=extension)
    return Record(**values)

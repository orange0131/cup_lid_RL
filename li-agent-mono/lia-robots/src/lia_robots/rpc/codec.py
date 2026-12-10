"""Versioned, bounded wire values; decoding never imports or executes client-supplied types."""

from collections.abc import Mapping
from dataclasses import fields
import math

import msgpack
import numpy as np
from inspect_robots.embodiment import EmbodimentInfo
from inspect_robots.scene import Scene, Target
from inspect_robots.spaces import (
    ActionSemantics,
    Box,
    CameraSpec,
    ObservationSpace,
    StateField,
    StateSpec,
)
from inspect_robots.types import Action, Observation, StepResult

from .image_format import EncodedImage

from ..core.embodiment import Chain, JointCoordinate, Model, NativeStream

VERSION = 2
MAX_SIZE = 64 * 1024 * 1024
_TYPES = {
    cls.__name__: cls
    for cls in (
        EncodedImage,
        EmbodimentInfo,
        Scene,
        Target,
        ActionSemantics,
        Box,
        CameraSpec,
        ObservationSpace,
        StateField,
        StateSpec,
        Action,
        Observation,
        StepResult,
        Chain,
        JointCoordinate,
        Model,
        NativeStream,
    )
}


def _encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf" or value.nbytes > MAX_SIZE:
            raise ValueError(
                "only bounded numeric arrays can cross the remote interface"
            )
        return msgpack.ExtType(
            1, pack([value.dtype.str, list(value.shape), value.tobytes()])
        )
    if type(value).__name__ in _TYPES and type(value) is _TYPES[type(value).__name__]:
        return msgpack.ExtType(
            2,
            pack(
                [
                    type(value).__name__,
                    {f.name: getattr(value, f.name) for f in fields(value)},
                ]
            ),
        )
    if isinstance(value, tuple):
        return msgpack.ExtType(3, pack(list(value)))
    if isinstance(value, frozenset):
        return msgpack.ExtType(4, pack(sorted(value)))
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported remote value: {type(value).__name__}")


def _decode(code, payload):
    value = unpack(payload)
    if code == 1:
        dtype, shape, data = value
        dtype = np.dtype(dtype)
        if (
            dtype.kind not in "biuf"
            or not isinstance(shape, list)
            or len(shape) > 32
            or any(type(n) is not int or n < 0 for n in shape)
            or not isinstance(data, bytes)
            or math.prod(shape) * dtype.itemsize != len(data)
        ):
            raise ValueError("invalid remote array")
        return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    if code == 2:
        name, values = value
        if name not in _TYPES or not isinstance(values, dict):
            raise ValueError("unknown remote type")
        return _TYPES[name](**values)
    if code == 3:
        return tuple(value)
    if code == 4:
        return frozenset(value)
    raise ValueError("unknown remote extension")


def pack(value) -> bytes:
    result = msgpack.packb(value, default=_encode, use_bin_type=True, strict_types=True)
    if len(result) > MAX_SIZE:
        raise ValueError("remote message exceeds 64 MiB")
    return result


def unpack(data: bytes):
    if not isinstance(data, bytes) or len(data) > MAX_SIZE:
        raise ValueError("expected a binary remote message of at most 64 MiB")
    return msgpack.unpackb(data, raw=False, ext_hook=_decode, strict_map_key=True)

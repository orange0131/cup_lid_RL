"""OpenPI msgpack-numpy wire format, matching rtc_inference_v21/pi05_wire.py."""

import msgpack
import numpy as np


def _pack(value):
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in "VOc":
        raise ValueError("unsupported array dtype")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    raise TypeError(f"unsupported wire value: {type(value)}")


def _unpack(value):
    if b"__ndarray__" in value:
        dtype = np.dtype(value[b"dtype"])
        if dtype.kind in "VOc":
            raise ValueError("unsupported array dtype")
        return np.frombuffer(value[b"data"], dtype=dtype).reshape(value[b"shape"])
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


def packb(value):
    return msgpack.packb(value, default=_pack)


def unpackb(value):
    return msgpack.unpackb(value, object_hook=_unpack)


class SingleFrankaClient:
    def __init__(self, uri, *, timeout_s=35.0):
        from websockets.sync.client import connect

        self.timeout_s = timeout_s
        self.socket = connect(
            uri,
            compression=None,
            max_size=16 * 1024 * 1024,
            open_timeout=timeout_s,
            close_timeout=1.0,
        )
        try:
            self.metadata = unpackb(self.socket.recv(timeout=timeout_s))
        except BaseException:
            self.close()
            raise

    def get_server_metadata(self):
        return self.metadata

    def infer(self, request):
        self.socket.send(packb(request))
        reply = self.socket.recv(timeout=self.timeout_s)
        if isinstance(reply, str):
            raise RuntimeError(reply)
        return unpackb(reply)

    def reset(self):
        pass

    def close(self):
        self.socket.close()

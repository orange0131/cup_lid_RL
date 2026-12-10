"""Lossless XOR/zlib images with codec-owned byte references."""

import zlib

import numpy as np

from .image_format import EncodedPayload, ImageCodec, rgb_size


class XorZlibCodec(ImageCodec):
    name = "xor-zlib-v1"
    parameters = {"level": (1, 0, 9), "keyframe_interval": (60, 1, 10000)}
    legacy_options = ("level", "keyframe_interval")

    def encoder(self, shape, options, backend):
        return XorEncoder(options)

    def decoder(self, shape, options):
        return XorDecoder(shape)


class XorEncoder:
    def __init__(self, options):
        self._level = options["level"]
        self._interval = options["keyframe_interval"]
        self._previous = None

    def encode(self, image, sequence):
        data = image.tobytes()
        kind = "key"
        if sequence % self._interval and self._previous is not None:
            delta = np.bitwise_xor(
                np.frombuffer(data, np.uint8), np.frombuffer(self._previous, np.uint8)
            ).tobytes()
            payload = zlib.compress(delta, self._level)
            kind = "xor"
        else:
            payload = zlib.compress(data, self._level)
        if len(payload) >= len(data):
            kind, payload = "raw", data
        self._previous = data
        return EncodedPayload(kind, zlib.crc32(data), payload)

    def close(self):
        self._previous = None


class XorDecoder:
    def __init__(self, shape):
        self._shape = shape
        self._previous = None

    def decode(self, frame):
        if frame.kind not in {"raw", "key", "xor"}:
            raise ValueError("invalid encoded frame")
        if frame.kind == "xor" and self._previous is None:
            raise ValueError("missing image reference")
        size = rgb_size(self._shape)
        if frame.kind == "raw":
            data = frame.payload
        else:
            decompressor = zlib.decompressobj()
            try:
                data = decompressor.decompress(frame.payload, size + 1)
            except zlib.error as error:
                raise ValueError("invalid compressed image") from error
            if (
                not decompressor.eof
                or decompressor.unused_data
                or decompressor.unconsumed_tail
            ):
                raise ValueError("incomplete or oversized compressed image")
        if len(data) != size:
            raise ValueError("decoded image size mismatch")
        if frame.kind == "xor":
            data = np.bitwise_xor(
                np.frombuffer(data, np.uint8), np.frombuffer(self._previous, np.uint8)
            ).tobytes()
        if zlib.crc32(data) != frame.checksum:
            raise ValueError("image checksum mismatch")
        self._previous = data
        return np.frombuffer(data, dtype=np.uint8).reshape(self._shape).copy()

    def close(self):
        self._previous = None

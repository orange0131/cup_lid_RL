"""Bounded decoder for robot RPC xor-zlib-v1 RGB image payloads."""

import zlib

import numpy as np

KEYS = ("observation/image", "observation/wrist_image")
SHAPE = (224, 224, 3)
SIZE = 224 * 224 * 3


class StreamImages:
    def __init__(self):
        self.previous, self.sequence = {}, {}

    def decode(self, observation):
        result = dict(observation)
        for key in KEYS:
            frame = observation[key]
            sequence = frame.get("sequence")
            payload = frame.get("payload")
            kind = frame.get("kind")
            if (
                frame.get("codec") != "xor-zlib-v1"
                or type(sequence) is not int
                or sequence != self.sequence.get(key, -1) + 1
                or kind not in ("raw", "key", "xor")
                or not isinstance(payload, bytes)
                or not 0 < len(payload) <= SIZE
                or type(frame.get("checksum")) is not int
            ):
                raise ValueError("invalid or non-contiguous stream image")
            if kind == "raw":
                data = payload
            else:
                decompressor = zlib.decompressobj()
                data = decompressor.decompress(payload, SIZE + 1)
                if (
                    not decompressor.eof
                    or decompressor.unused_data
                    or decompressor.unconsumed_tail
                ):
                    raise ValueError("incomplete or oversized stream image")
            if len(data) != SIZE:
                raise ValueError("stream image size mismatch")
            if kind == "xor":
                if key not in self.previous:
                    raise ValueError("missing stream image reference")
                data = np.bitwise_xor(
                    np.frombuffer(data, np.uint8),
                    np.frombuffer(self.previous[key], np.uint8),
                ).tobytes()
            if zlib.crc32(data) != frame["checksum"]:
                raise ValueError("stream image checksum mismatch")
            self.previous[key], self.sequence[key] = data, sequence
            result[key] = np.frombuffer(data, np.uint8).reshape(SHAPE)
        return result

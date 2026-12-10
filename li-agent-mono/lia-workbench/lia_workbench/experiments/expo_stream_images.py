"""Model-image wire adapter for the existing lossless robot RPC codec."""

from dataclasses import asdict
import zlib

from lia_robots.rpc.image_format import EncodedPayload
from lia_robots.rpc.xor_codec import XorEncoder

KEYS = ("observation/image", "observation/wrist_image")


class StreamImages:
    name = "xor-zlib-v1"

    def __init__(self):
        self.encoders = {
            key: XorEncoder(dict(level=1, keyframe_interval=60)) for key in KEYS
        }
        self.sequence = 0

    def encode(self, observation):
        result = dict(observation)
        for key, encoder in self.encoders.items():
            image = observation[key]
            frame = encoder.encode(image, self.sequence)
            if frame.kind in ("xor", "raw"):
                raw = image.tobytes()
                keyframe = zlib.compress(raw, 1)
                if len(keyframe) < len(frame.payload):
                    frame = EncodedPayload("key", zlib.crc32(raw), keyframe)
            result[key] = dict(codec=self.name, sequence=self.sequence, **asdict(frame))
        self.sequence += 1
        return result

    def close(self):
        for encoder in self.encoders.values():
            encoder.close()
        self.sequence = 0

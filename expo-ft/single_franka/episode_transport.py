"""Decode the negotiated rtc-observations-zlib-v1 completed-episode format."""

import zlib

import numpy as np

ENCODING = "rtc-observations-zlib-v1"
PAGE_STEPS = 32
IMAGE_KEYS = ("observation/image", "observation/wrist_image")
IMAGE_BYTES = 224 * 224 * 3


def decode_page(page):
    if page.get("encoding") != ENCODING:
        raise ValueError("unsupported RTC episode encoding")
    rows, observations, blob = page["transitions"], page["observations"], page["image_blob"]
    if (not isinstance(rows, list) or not 1 <= len(rows) <= PAGE_STEPS
            or not isinstance(observations, list) or not 1 <= len(observations) <= 2 * len(rows)
            or not isinstance(blob, bytes) or len(blob) > 20 * 1024 * 1024):
        raise ValueError("invalid compact episode bounds")
    expected = len(observations) * len(IMAGE_KEYS) * IMAGE_BYTES
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(blob, expected + 1)
    except zlib.error as error:
        raise ValueError("corrupt compact episode images") from error
    if (len(raw) != expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail):
        raise ValueError("invalid compact episode image size/stream")
    decoded = []
    for index, observation in enumerate(observations):
        if not isinstance(observation, dict) or any(key in observation for key in IMAGE_KEYS):
            raise ValueError("invalid compact observation metadata")
        observation = dict(observation)
        for camera, key in enumerate(IMAGE_KEYS):
            offset = (index * len(IMAGE_KEYS) + camera) * IMAGE_BYTES
            observation[key] = np.frombuffer(raw, dtype=np.uint8, count=IMAGE_BYTES, offset=offset).reshape(224, 224, 3)
        decoded.append(observation)
    result = []
    for row in rows:
        row = dict(row)
        for key in ("observations", "next_observations"):
            index = row[key]
            if type(index) is not int or not 0 <= index < len(decoded):
                raise ValueError("invalid compact observation index")
            row[key] = decoded[index]
        result.append(row)
    return result

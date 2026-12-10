"""Lossless, bounded upload pages for completed EXPO episodes."""

import time
import zlib

import numpy as np

ENCODING = "rtc-observations-zlib-v1"
PAGE_STEPS = 32
IMAGE_KEYS = ("observation/image", "observation/wrist_image")


def _same_observation(left, right):
    if left is right:
        return True
    if left.keys() != right.keys():
        return False
    for key, value in left.items():
        other = right[key]
        if isinstance(value, np.ndarray):
            if (not isinstance(other, np.ndarray) or value.dtype != other.dtype
                    or value.shape != other.shape or value.tobytes() != other.tobytes()):
                return False
        elif type(value) is not type(other) or value != other:
            return False
    return True


def encode_page(rows):
    if not 1 <= len(rows) <= PAGE_STEPS:
        raise ValueError("invalid compact episode page length")
    started = time.monotonic()
    observations, records, image_parts = [], [], []
    previous_next, previous_index = None, None

    def append(observation):
        for key in IMAGE_KEYS:
            image = observation[key]
            if image.shape != (224, 224, 3) or image.dtype != np.uint8:
                raise ValueError("invalid compact episode image")
            image_parts.append(image.tobytes())
        observations.append({k: v for k, v in observation.items() if k not in IMAGE_KEYS})
        return len(observations) - 1

    for row in rows:
        current = row["observations"]
        current_index = (
            previous_index
            if previous_next is not None and _same_observation(previous_next, current)
            else append(current)
        )
        next_index = append(row["next_observations"])
        records.append({**row, "observations": current_index, "next_observations": next_index})
        previous_next, previous_index = row["next_observations"], next_index
    raw = b"".join(image_parts)
    compressed = zlib.compress(raw, level=1)
    return dict(
        encoding=ENCODING,
        transitions=records,
        observations=observations,
        image_blob=compressed,
        encode_s=time.monotonic() - started,
    )

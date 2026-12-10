import zlib

import numpy as np
import pytest

from lia_workbench.experiments.expo_stream_images import StreamImages, KEYS
from single_franka.stream_images import StreamImages as Decoder


def observation(image):
    return {
        KEYS[0]: image,
        KEYS[1]: image.copy(),
        "observation/state": np.zeros(58, np.float32),
    }


def test_robot_rpc_codec_and_remote_decoder_match_for_static_and_moving_rgb():
    encoder, decoder = StreamImages(), Decoder()
    rng = np.random.default_rng(71)
    image = rng.integers(0, 256, (224, 224, 3), np.uint8)
    for index in range(65):
        if index % 3:
            image = np.roll(image, 7, axis=0).copy()
        else:
            image[:4] = index
        before = image.copy()
        encoded = encoder.encode(observation(image))
        decoded = decoder.decode(encoded)
        for key in KEYS:
            np.testing.assert_array_equal(decoded[key], image)
            assert len(encoded[key]["payload"]) <= len(
                zlib.compress(image.tobytes(), 1)
            )
        np.testing.assert_array_equal(image, before)
    encoder.close()
    first = encoder.encode(observation(image))
    assert first[KEYS[0]]["sequence"] == 0 and first[KEYS[0]]["kind"] in ("key", "raw")


@pytest.mark.parametrize("corruption", ["sequence", "checksum", "oversize"])
def test_corrupt_or_missing_image_reference_is_rejected(corruption):
    packet = StreamImages().encode(observation(np.zeros((224, 224, 3), np.uint8)))
    frame = packet[KEYS[0]]
    if corruption == "sequence":
        frame["sequence"] = 1
    elif corruption == "checksum":
        frame["checksum"] ^= 1
    else:
        frame["payload"] = zlib.compress(bytes(224 * 224 * 3 + 1), 1)
    with pytest.raises(ValueError):
        Decoder().decode(packet)

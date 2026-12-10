from dataclasses import replace
import os
import zlib

import numpy as np
import pytest
from inspect_robots.spaces import CameraSpec
from inspect_robots.types import Observation

from lia_robots.rpc.image_codec import (
    ImageEncoder,
    ImageDecoder,
    transport_options,
    validate_options,
)
from lia_robots.rpc.codec import pack, unpack

CAMERAS = (CameraSpec("cam0", 80, 96),)


def observation(index=0, shape=(80, 96, 3)):
    h, w, _ = shape
    y, x = np.mgrid[:h, :w]
    image = np.stack(
        (x * 120 // w + 60, y * 120 // h + 30, (x + y) * 70 // (w + h) + 80), axis=-1
    ).astype(np.uint8)
    left = (index * 4) % (w - 16)
    image[10:26, left : left + 16] = [160, 100, 60]
    return Observation(
        images={"cam0": image},
        image_times={"cam0": 123.0},
        state_time=200.0 + index,
        state={"joint_pos": np.arange(54)},
        extra={"clock_id": "test", "sample_id": index},
    )


def pair(**options):
    return ImageEncoder(CAMERAS, codec="h264-v1", **options), ImageDecoder(
        CAMERAS, codec="h264-v1"
    )


def test_h264_each_input_returns_current_frame_without_flush_or_future_frame():
    encoder, decoder = pair(keyframe_interval=3, quality=23)
    kinds = []
    for index in range(8):
        source = observation(index)
        wire = encoder.encode(source)
        kinds.append(wire.images["cam0"].kind)
        actual = decoder.decode(unpack(pack(wire)))
        assert actual.state_time == source.state_time
        assert actual.image_times == source.image_times
        assert actual.extra == source.extra
        np.testing.assert_array_equal(
            actual.state["joint_pos"], source.state["joint_pos"]
        )
        image = actual.images["cam0"]
        assert image.shape == source.images["cam0"].shape and image.dtype == np.uint8
        assert np.mean((image.astype(float) - source.images["cam0"]) ** 2) < 65
    assert kinds == ["key", "inter", "inter", "key", "inter", "inter", "key", "inter"]
    encoder.close()
    decoder.close()


def test_h264_reset_resize_missing_camera_and_client_mutation():
    encoder, decoder = pair()
    initial = encoder.encode(observation())
    actual = decoder.decode(initial)
    actual.images["cam0"][:] = 255
    for index in range(1, 3):
        encoder.reset()
        wire = encoder.encode(observation(index))
        assert (
            wire.images["cam0"].sequence == 0
            and wire.images["cam0"].generation == index
        )
        actual = decoder.decode(wire)
        assert np.mean(actual.images["cam0"]) < 200
    decoder.decode(encoder.encode(Observation()))
    restored = encoder.encode(observation(3, (64, 128, 3)))
    assert restored.images["cam0"].sequence == 0
    assert decoder.decode(restored).images["cam0"].shape == (64, 128, 3)
    encoder.close()
    decoder.close()
    assert not encoder._contexts and not decoder._contexts
    with pytest.raises(ValueError, match="closed"):
        encoder.encode(observation())
    with pytest.raises(ValueError, match="closed"):
        decoder.decode(initial)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda f: replace(f, sequence=f.sequence + 1),
        lambda f: replace(f, generation=f.generation + 1),
        lambda f: replace(f, checksum=f.checksum ^ 1),
        lambda f: replace(f, payload=b"broken", checksum=zlib.crc32(b"broken")),
        lambda f: replace(f, kind="key"),
        lambda f: replace(f, shape=(16, 16, 3)),
        lambda f: replace(f, shape=(100000, 100000, 3)),
        lambda f: replace(f, shape=(80, 95, 3)),
        lambda f: replace(f, codec="xor-zlib-v1"),
    ],
)
def test_h264_rejects_broken_streams_and_false_headers(mutate):
    encoder, decoder = pair()
    decoder.decode(encoder.encode(observation()))
    wire = encoder.encode(observation(1))
    wire = replace(wire, images={"cam0": mutate(wire.images["cam0"])})
    with pytest.raises(ValueError):
        decoder.decode(wire)
    encoder.close()
    decoder.close()


def test_h264_bitstream_resolution_is_bounded_before_decoding():
    encoder, _ = pair()
    wire = encoder.encode(observation())
    frame = replace(wire.images["cam0"], shape=(16, 16, 3))
    decoder = ImageDecoder(CAMERAS, codec="h264-v1")
    with pytest.raises(ValueError):
        decoder.decode(replace(wire, images={"cam0": frame}))
    encoder.close()
    decoder.close()


def test_h264_missing_reference_and_replay_fail():
    encoder, decoder = pair()
    first = encoder.encode(observation())
    second = encoder.encode(observation(1))
    with pytest.raises(ValueError):
        decoder.decode(second)
    decoder.decode(first)
    with pytest.raises(ValueError):
        decoder.decode(first)
    encoder.close()
    decoder.close()


def test_h264_rejects_odd_dimensions_without_resizing():
    encoder, decoder = pair()
    with pytest.raises(ValueError, match="even"):
        encoder.encode(observation(shape=(81, 96, 3)))
    encoder.close()
    decoder.close()


@pytest.mark.parametrize("quality", [-1, 52, True, 23.5])
def test_h264_quality_validation(quality):
    with pytest.raises(ValueError):
        transport_options("h264-v1", quality=quality)


def test_h264_negotiation_is_distinct_from_lossless_options():
    options = transport_options("h264-v1", quality=20, keyframe_interval=12)
    assert options == {"codec": "h264-v1", "quality": 20, "keyframe_interval": 12}
    assert validate_options(options) == options
    with pytest.raises(ValueError):
        validate_options({**options, "level": 1})


def test_h264_missing_dependency_is_clear_and_does_not_break_zlib(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(ImportError, match="h264"):
        pair()
    encoder = ImageEncoder(CAMERAS)
    assert encoder.encode(observation()).images["cam0"].codec == "xor-zlib-v1"


@pytest.mark.skipif(
    os.environ.get("LIA_TEST_NVENC") != "1", reason="explicit local GPU opt-in"
)
def test_nvenc_emits_each_current_frame_and_matches_cpu_decode():
    cameras = (CameraSpec("cam0", 144, 192),)
    encoder = ImageEncoder(
        cameras, codec="h264-v1", encoder="nvenc", quality=23, keyframe_interval=3
    )
    decoder = ImageDecoder(cameras, codec="h264-v1")
    for index in range(8):
        source = observation(index, (144, 192, 3))
        wire = encoder.encode(source)
        actual = decoder.decode(unpack(pack(wire)))
        assert wire.images["cam0"].kind == ("key" if index % 3 == 0 else "inter")
        if index % 3 == 0:
            independent = ImageDecoder(cameras, codec="h264-v1")
            key = replace(wire.images["cam0"], sequence=0, generation=0)
            fresh = independent.decode(replace(wire, images={"cam0": key}))
            np.testing.assert_array_equal(fresh.images["cam0"], actual.images["cam0"])
            independent.close()
        assert (
            np.mean((actual.images["cam0"].astype(float) - source.images["cam0"]) ** 2)
            < 65
        )
    encoder.close()
    decoder.close()


def test_h264_non_macroblock_dimensions_and_independent_periodic_keyframe():
    encoder, decoder = pair(keyframe_interval=2)
    for index in range(3):
        wire = encoder.encode(observation(index, (82, 98, 3)))
        assert decoder.decode(wire).images["cam0"].shape == (82, 98, 3)
    key = replace(wire.images["cam0"], sequence=0, generation=0)
    independent = ImageDecoder(CAMERAS, codec="h264-v1")
    assert independent.decode(replace(wire, images={"cam0": key})).images[
        "cam0"
    ].shape == (82, 98, 3)
    encoder.close()
    decoder.close()
    independent.close()


def test_h264_failed_first_decode_releases_native_context():
    encoder, decoder = pair()
    wire = encoder.encode(observation())
    frame = replace(wire.images["cam0"], shape=(16, 16, 3))
    with pytest.raises(ValueError):
        decoder.decode(replace(wire, images={"cam0": frame}))
    decoder.close()
    encoder.close()
    assert not decoder._contexts and not encoder._contexts


def test_h264_rejects_multiple_access_units_in_one_observation():
    encoder, decoder = pair()
    first = encoder.encode(observation())
    second = encoder.encode(observation(1))
    payload = first.images["cam0"].payload + second.images["cam0"].payload
    combined = replace(
        first.images["cam0"], payload=payload, checksum=zlib.crc32(payload)
    )
    try:
        with pytest.raises(ValueError):
            decoder.decode(replace(first, images={"cam0": combined}))
    finally:
        encoder.close()
        decoder.close()

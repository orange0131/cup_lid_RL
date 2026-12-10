from dataclasses import replace
import zlib

import numpy as np
import pytest
from inspect_robots.spaces import CameraSpec
from inspect_robots.types import Observation, StepResult

from lia_robots.rpc import image_codec as codec
from lia_robots.rpc import image_format
from lia_robots.rpc.codec import pack, unpack

CAMERAS = (CameraSpec("cam0", 80, 96), CameraSpec("cam1", 80, 96))


def frame(index=0):
    image = np.random.default_rng(7).integers(0, 256, (80, 96, 3), dtype=np.uint8)
    image[10:20, index : index + 10] = 0
    return image


def observation(index=0):
    return Observation(
        images={"cam0": frame(index), "cam1": frame(index + 2)},
        state={"joint_pos": np.arange(54, dtype=np.float64)},
        state_time=17 + index / 20,
        image_times={"cam0": 13.0, "cam1": 14.0},
        extra={"clock_id": "test", "sample_id": index},
    )


def pair(**options):
    return codec.ImageEncoder(CAMERAS, **options), codec.ImageDecoder(CAMERAS)


def test_current_frame_round_trip_uses_temporal_state_and_keeps_metadata():
    encoder, decoder = pair()
    sizes = []
    for index in range(8):
        source = StepResult(observation(index), reward=1.5, info={"action": index})
        wire = encoder.encode(source)
        encoded = pack({"id": index, "result": wire})
        sizes.append(len(encoded))
        result = decoder.decode(unpack(encoded)["result"])
        assert result.reward == 1.5 and result.info == {"action": index}
        assert result.observation.image_times == source.observation.image_times
        assert result.observation.state_time == source.observation.state_time
        assert result.observation.extra == source.observation.extra
        np.testing.assert_array_equal(
            result.observation.state["joint_pos"], np.arange(54)
        )
        for name, image in result.observation.images.items():
            np.testing.assert_array_equal(image, source.observation.images[name])
            assert image.dtype == np.uint8
        if index:
            assert wire.observation.images["cam0"].kind == "xor"
    assert sum(sizes) < 0.3 * sum(
        len(
            pack(
                {
                    "id": i,
                    "result": StepResult(
                        observation(i), reward=1.5, info={"action": i}
                    ),
                }
            )
        )
        for i in range(8)
    )


def test_returned_and_input_arrays_do_not_mutate_references():
    encoder, decoder = pair()
    obs = observation()
    result = decoder.decode(encoder.encode(obs))
    obs.images["cam0"][:] = 0
    result.images["cam0"][:] = 255
    np.testing.assert_array_equal(
        decoder.decode(encoder.encode(observation(1))).images["cam0"], frame(1)
    )


def test_reset_missing_camera_resize_and_repeated_source():
    encoder, decoder = pair()
    first = encoder.encode(observation())
    decoder.decode(first)
    repeated = encoder.encode(observation())
    assert repeated.images["cam0"].sequence == 1
    np.testing.assert_array_equal(decoder.decode(repeated).images["cam0"], frame())
    for _ in range(2):
        encoder.reset()
        reset = encoder.encode(observation())
        assert reset.images["cam0"].sequence == 0
        assert reset.images["cam0"].generation > first.images["cam0"].generation
        decoder.decode(reset)
    decoder.decode(encoder.encode(Observation()))
    restored = encoder.encode(observation(2))
    assert restored.images["cam0"].sequence == 0
    decoder.decode(restored)
    resized = replace(
        observation(), images={"cam0": np.ones((41, 50, 3), dtype=np.uint8)}
    )
    resized_wire = encoder.encode(resized)
    assert resized_wire.images["cam0"].sequence == 0
    np.testing.assert_array_equal(
        decoder.decode(resized_wire).images["cam0"], resized.images["cam0"]
    )
    encoder.close()
    decoder.close()
    with pytest.raises(ValueError, match="closed"):
        encoder.encode(observation())
    with pytest.raises(ValueError, match="closed"):
        decoder.decode(first)


def test_periodic_keyframes_and_isolated_sessions():
    encoder, decoder = pair(keyframe_interval=2)
    other_encoder, other_decoder = pair()
    for i in range(5):
        wire = encoder.encode(observation(i))
        assert (wire.images["cam0"].kind != "xor") == (i % 2 == 0)
        decoder.decode(wire)
        other_decoder.decode(other_encoder.encode(observation(7 - i)))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda f: replace(f, sequence=f.sequence + 1),
        lambda f: replace(f, generation=f.generation + 1),
        lambda f: replace(f, checksum=0),
        lambda f: replace(f, payload=b"broken"),
        lambda f: replace(f, payload=f.payload + b"trailing"),
        lambda f: replace(f, shape=(100000000, 80, 3)),
        lambda f: replace(f, shape=(80, 96, 4)),
        lambda f: replace(f, codec="unknown"),
        lambda f: replace(f, kind="unknown"),
        lambda f: replace(f, sequence=True),
        lambda f: replace(f, payload=zlib.compress(b"0" * (80 * 96 * 3 + 1))),
    ],
)
def test_corrupt_frame_is_rejected(mutation):
    encoder, decoder = pair()
    decoder.decode(encoder.encode(observation()))
    wire = encoder.encode(observation(1))
    broken = replace(
        wire, images={**wire.images, "cam0": mutation(wire.images["cam0"])}
    )
    with pytest.raises(ValueError):
        decoder.decode(broken)


def test_missing_reference_and_replayed_keyframe_are_rejected():
    encoder, decoder = pair()
    first = encoder.encode(observation())
    delta = encoder.encode(observation(1))
    with pytest.raises(ValueError):
        decoder.decode(delta)
    decoder = codec.ImageDecoder(CAMERAS)
    decoder.decode(first)
    with pytest.raises(ValueError):
        decoder.decode(first)


def test_bounded_cameras_and_observation_pixels(monkeypatch):
    with pytest.raises(ValueError):
        codec.ImageEncoder(tuple(CameraSpec(str(i), 1, 1) for i in range(33)))
    encoder, decoder = pair()
    with pytest.raises(ValueError):
        encoder.encode(replace(observation(), images={"unknown": frame()}))
    encoder, decoder = pair()
    wire = encoder.encode(observation())
    monkeypatch.setattr(image_format, "MAX_IMAGE_BYTES", 100)
    with pytest.raises(ValueError):
        decoder.decode(wire)
    with pytest.raises(ValueError):
        encoder.encode(observation())


def test_non_rgb_sensor_arrays_keep_their_original_representation():
    cameras = (*CAMERAS, CameraSpec("touch", 2, 3, 1))
    image = np.ones((2, 3, 1), dtype=np.uint8)
    obs = replace(
        observation(),
        images={"touch": image},
        state={"depth": np.array([np.nan], dtype=np.float32)},
    )
    encoder, decoder = codec.ImageEncoder(cameras), codec.ImageDecoder(cameras)
    result = decoder.decode(unpack(pack(encoder.encode(obs))))
    np.testing.assert_array_equal(result.images["touch"], image)
    assert np.isnan(result.state["depth"][0])


def test_total_reference_budget_and_raw_fallback(monkeypatch):
    encoder, decoder = pair(level=0)
    wire = encoder.encode(observation())
    assert all(f.kind == "raw" for f in wire.images.values())
    np.testing.assert_array_equal(decoder.decode(wire).images["cam0"], frame())
    monkeypatch.setattr(image_format, "MAX_REFERENCE_BYTES", frame().nbytes)
    with pytest.raises(ValueError, match="budget"):
        codec.ImageDecoder(CAMERAS).decode(wire)
    with pytest.raises(ValueError, match="budget"):
        codec.ImageEncoder(CAMERAS).encode(observation())


def test_noncontiguous_arrays_and_different_frames_with_identical_timestamps():
    encoder, decoder = pair()
    for index in range(3):
        image = frame(index)[:, ::-1]
        obs = replace(
            observation(index), images={"cam0": image}, image_times={"cam0": 42.0}
        )
        actual = decoder.decode(encoder.encode(obs))
        np.testing.assert_array_equal(actual.images["cam0"], image)
        assert actual.image_times == {"cam0": 42.0}


@pytest.mark.parametrize(
    "options",
    [
        {"level": True},
        {"level": -1},
        {"level": 10},
        {"keyframe_interval": 0},
        {"keyframe_interval": 1.5},
    ],
)
def test_invalid_options_are_rejected(options):
    with pytest.raises(ValueError):
        codec.ImageEncoder(CAMERAS, **options)

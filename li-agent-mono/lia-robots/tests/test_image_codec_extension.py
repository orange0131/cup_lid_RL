from dataclasses import replace
import zlib
import threading

import numpy as np
import pytest
from inspect_robots.scene import Scene
from inspect_robots.spaces import CameraSpec
from inspect_robots.types import Observation

from lia_robots.daemon import EmbodimentServer
from lia_robots.robots.mock import MockEmbodiment
from lia_robots.robots.remote import connect, get_image_capabilities


@pytest.mark.parametrize("failure", [None, "encode", "decode"])
@pytest.mark.parametrize("backend", ["x264", "test-backend"])
def test_registered_codec_owns_options_payload_and_contexts(
    monkeypatch, failure, backend
):
    from lia_robots.rpc.image_codecs import CODECS
    from lia_robots.rpc.image_format import ImageCodec, EncodedPayload

    contexts = []
    broken = {"stage": None}

    class Encoder:
        def __init__(self, shape, options):
            self.shape, self.bias = shape, options["bias"]
            self.quality = options["quality"]
            self.closed = False
            self.sequences = []
            contexts.append(self)

        def encode(self, image, sequence):
            self.sequences.append(sequence)
            if broken["stage"] == "encode":
                return None
            payload = np.add(image, self.bias, dtype=np.uint8).tobytes()
            return EncodedPayload("literal", zlib.crc32(payload), payload)

        def close(self):
            self.closed = True

    class Decoder:
        def __init__(self, shape, options):
            self.shape, self.bias = shape, options["bias"]
            self.quality = options["quality"]
            self.closed = False
            contexts.append(self)

        def decode(self, frame):
            if broken["stage"] == "decode":
                return np.zeros(self.shape, dtype=np.float32)
            if frame.kind != "literal" or zlib.crc32(frame.payload) != frame.checksum:
                raise ValueError("invalid test codec payload")
            pixels = np.frombuffer(frame.payload, np.uint8).reshape(self.shape)
            return np.subtract(pixels, self.bias, dtype=np.uint8)

        def close(self):
            self.closed = True

    class TestCodec(ImageCodec):
        name = "test-bias-v1"
        parameters = {"bias": (7, 0, 255), "quality": (77, 0, 100)}
        backends = ("test-backend",)

        def encoder(self, shape, options, backend):
            assert backend == "test-backend"
            return Encoder(shape, options)

        def decoder(self, shape, options):
            return Decoder(shape, options)

    class Body(MockEmbodiment):
        def __init__(self):
            super().__init__()
            self.image = np.arange(16 * 20 * 3, dtype=np.uint8).reshape(16, 20, 3)
            self.present = True
            self.stopped = threading.Event()
            self.info = replace(
                self.info,
                observation_space=replace(
                    self.info.observation_space, cameras=(CameraSpec("cam", 16, 20),)
                ),
            )

        def get_observation(self):
            return Observation(
                images={"cam": self.image} if self.present else {},
                image_times={"cam": 123.0},
                state_time=456.0,
            )

        def reset(self, scene, *, seed=None):
            return self.get_observation()

        def stop(self):
            self.stopped.set()

    monkeypatch.setitem(CODECS, TestCodec.name, TestCodec())
    body = Body()
    with EmbodimentServer(
        body,
        robot_id="test",
        endpoint="ws://127.0.0.1:0",
        image_transports=["h264-v1", TestCodec.name],
        image_encoder=backend,
    ) as server:
        capabilities = get_image_capabilities(server.endpoint, robot_id="test")
        assert [item["codec"] for item in capabilities] == [
            "raw",
            "h264-v1",
            TestCodec.name,
        ]
        assert capabilities[1]["encoder"] == "x264"
        assert [capabilities[0], capabilities[2]] == [
            {"codec": "raw"},
            {
                "codec": TestCodec.name,
                "bias": {"min": 0, "max": 255},
                "quality": {"min": 0, "max": 100},
                "encoder": "test-backend",
            },
        ]
        with connect(
            server.endpoint, robot_id="test", image_transport="h264-v1"
        ) as h264:
            assert h264.image_encoder == "x264"
            assert (
                h264.reset(Scene("test", "hold")).images["cam"].shape
                == body.image.shape
            )
        with pytest.raises(ValueError):
            connect(
                server.endpoint,
                robot_id="test",
                image_transport=TestCodec.name,
                image_options={"unknown": 3},
            )
        with connect(
            server.endpoint,
            robot_id="test",
            image_transport=TestCodec.name,
            image_options={"bias": 43},
        ) as client:
            assert client.image_encoder == "test-backend"
            for _ in range(2):
                actual = client.reset(Scene("test", "hold"))
                np.testing.assert_array_equal(actual.images["cam"], body.image)
            with connect(
                server.endpoint,
                robot_id="test",
                image_transport=TestCodec.name,
                image_options={"bias": 90},
            ) as observer:
                actual = observer.get_observation()
                np.testing.assert_array_equal(actual.images["cam"], body.image)
                assert (
                    actual.image_times == {"cam": 123.0} and actual.state_time == 456.0
                )
            body.present = False
            assert client.get_observation().images == {}
            body.present = True
            body.image = body.image[:8, :10]
            np.testing.assert_array_equal(
                client.get_observation().images["cam"], body.image
            )
            if failure is not None:
                body.stopped.clear()
                broken["stage"] = failure
                with pytest.raises(ConnectionError):
                    client.get_observation()
                assert body.stopped.wait(2)
    assert contexts and all(c.closed for c in contexts)
    assert all(c.quality == 77 for c in contexts)
    assert all(c.sequences[0] == 0 for c in contexts if isinstance(c, Encoder))

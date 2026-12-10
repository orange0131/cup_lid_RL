from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import multiprocessing
import threading
import time

import numpy as np
import pytest
from inspect_robots.scene import Scene
from inspect_robots.spaces import Box, CameraSpec, ObservationSpace
from inspect_robots.types import Action, Observation, StepResult

from lia_robots.daemon import EmbodimentServer, RobotDaemon, RobotInstance
from lia_robots.robots.mock import MockEmbodiment
from lia_robots.robots.remote import connect
from lia_robots.rpc.codec import VERSION, pack, unpack
from lia_robots.rpc.image_codec import CODEC, ImageEncoder, EncodedImage
from lia_robots.rpc.transport import dial

SCENE = Scene("image-test", "hold")


class CameraBody(MockEmbodiment):
    def __init__(self):
        super().__init__()
        self.info = replace(
            self.info,
            action_space=Box((54,), -np.ones(54), np.ones(54)),
            observation_space=ObservationSpace(
                cameras=tuple(CameraSpec(f"cam{i}", 80, 96) for i in range(3))
            ),
        )
        self.index = 0
        self.action = np.zeros(54)
        self.stopped = threading.Event()

    def reset(self, scene, *, seed=None):
        self.index = 0
        return self.get_observation()

    def step(self, action):
        self.action = action.data.copy()
        self.index += 1
        return StepResult(self.get_observation(), info={"action_index": self.index})

    def get_observation(self):
        index = self.index
        images = {}
        for camera in range(3):
            image = np.random.default_rng(camera).integers(
                0, 256, (80, 96, 3), dtype=np.uint8
            )
            image[10:20, index % 60 : index % 60 + 10] = camera
            images[f"cam{camera}"] = image
        return Observation(
            images=images,
            state={"joint_pos": self.action.copy()},
            state_time=10 + index / 20,
            image_times={f"cam{i}": 9 + (index // (i + 1)) / 20 for i in range(3)},
            extra={"clock_id": self.clock.id, "index": index},
        )

    def stop(self):
        self.stopped.set()


def serve_child(ready, stop, mode):
    with EmbodimentServer(
        CameraBody(), robot_id="test", endpoint="ws://127.0.0.1:0", image_transport=mode
    ) as server:
        ready.send(server.endpoint)
        stop.recv()


@pytest.mark.parametrize("mode", ["raw", CODEC, "h264-v1"])
def test_process_54d_three_cameras_reset_step_stop_and_reconnect(mode):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    stop_parent, stop_child = context.Pipe()
    process = context.Process(target=serve_child, args=(child, stop_child, mode))
    process.start()
    try:
        assert parent.poll(10)
        endpoint = parent.recv()
        for reconnect in range(2):
            with connect(endpoint, robot_id="test", image_transport=mode) as client:
                for reset in range(2):
                    obs = client.reset(SCENE)
                    assert obs.extra["index"] == 0
                    assert client.clock.id == obs.extra["clock_id"]
                    for index in range(1, 7):
                        action = np.linspace(0, index / 10, 54)
                        result = client.step(Action(action))
                        obs = result.observation
                        assert result.info == {"action_index": index}
                        assert obs.state_time == 10 + index / 20
                        assert obs.image_times == {
                            f"cam{i}": 9 + (index // (i + 1)) / 20 for i in range(3)
                        }
                        np.testing.assert_array_equal(obs.state["joint_pos"], action)
                        expected = CameraBody()
                        expected.index = index
                        for name, image in obs.images.items():
                            expected_image = expected.get_observation().images[name]
                            if mode == "h264-v1":
                                assert (
                                    image.shape == expected_image.shape
                                    and image.dtype == np.uint8
                                )
                                assert (
                                    np.mean((image.astype(float) - expected_image) ** 2)
                                    < 5000
                                )
                            else:
                                np.testing.assert_array_equal(image, expected_image)
                client.stop()
    finally:
        stop_parent.send(None)
        process.join(10)
        if process.is_alive():
            process.kill()
            process.join()
        parent.close()
        child.close()
        stop_parent.close()
        stop_child.close()
    assert process.exitcode == 0


def test_opt_in_raw_compatibility_and_rejected_negotiation():
    with EmbodimentServer(
        CameraBody(), robot_id="test", endpoint="ws://127.0.0.1:0"
    ) as server:
        with pytest.raises(Exception):
            connect(server.endpoint, robot_id="test", image_transport=CODEC)
        with connect(server.endpoint, robot_id="test") as client:
            assert isinstance(client.reset(SCENE).images["cam0"], np.ndarray)
    with EmbodimentServer(
        CameraBody(),
        robot_id="test",
        endpoint="ws://127.0.0.1:0",
        image_transport=CODEC,
    ) as server:
        with connect(server.endpoint, robot_id="test") as client:
            assert client.image_transport == "raw"
            client.reset(SCENE)
        with dial(server.endpoint) as wire:
            wire.send(
                pack(
                    {
                        "version": VERSION,
                        "robot_id": "test",
                        "image_transport": {
                            "codec": CODEC,
                            "level": 99,
                            "keyframe_interval": 60,
                        },
                    }
                )
            )
            with pytest.raises(Exception):
                wire.recv(timeout=2)


@pytest.mark.parametrize("mode", [CODEC, "h264-v1"])
def test_concurrent_replies_and_session_isolation(mode):
    with EmbodimentServer(
        CameraBody(),
        robot_id="test",
        endpoint="ws://127.0.0.1:0",
        image_transport=mode,
    ) as server:
        with (
            connect(server.endpoint, robot_id="test", image_transport=mode) as owner,
            connect(server.endpoint, robot_id="test", image_transport=mode) as observer,
        ):
            owner.reset(SCENE)
            with ThreadPoolExecutor(4) as pool:
                for _ in range(12):
                    futures = [
                        pool.submit(client.get_observation)
                        for client in (owner, observer, owner, observer)
                    ]
                    for future in futures:
                        assert future.result().images["cam1"].shape == (80, 96, 3)
            owner.reset(SCENE)
            for client in (owner, observer):
                obs = client.get_observation()
                assert obs.extra["index"] == 0
                assert obs.images["cam0"].shape == (80, 96, 3)


@pytest.mark.parametrize("mode", [CODEC, "h264-v1"])
def test_stop_executes_while_encoding_is_blocked(monkeypatch, mode):
    entered, release = threading.Event(), threading.Event()
    original = ImageEncoder.encode

    def slow(self, value):
        if isinstance(value, StepResult):
            entered.set()
            assert release.wait(5)
        return original(self, value)

    monkeypatch.setattr(ImageEncoder, "encode", slow)
    body = CameraBody()
    with EmbodimentServer(
        body,
        robot_id="test",
        endpoint="ws://127.0.0.1:0",
        image_transport=mode,
        heartbeat_s=0.05,
    ) as server:
        with connect(
            server.endpoint, robot_id="test", image_transport=mode, heartbeat_s=0.05
        ) as client:
            client.reset(SCENE)
            with ThreadPoolExecutor(2) as pool:
                step = pool.submit(client.step, Action(np.zeros(54)))
                assert entered.wait(2)
                stop = pool.submit(client.stop)
                try:
                    assert body.stopped.wait(1)
                    time.sleep(0.2)
                finally:
                    release.set()
                step.result()
                stop.result()


@pytest.mark.parametrize("mode", [CODEC, "h264-v1"])
def test_decoder_failure_closes_session_and_stops_without_replaying_action(
    monkeypatch, mode
):
    original = ImageEncoder.encode

    def corrupt(self, value):
        wire = original(self, value)
        if isinstance(wire, StepResult):
            obs = wire.observation
            images = dict(obs.images)
            images["cam0"] = replace(images["cam0"], sequence=999)
            return replace(wire, observation=replace(obs, images=images))
        return wire

    monkeypatch.setattr(ImageEncoder, "encode", corrupt)
    body = CameraBody()
    with EmbodimentServer(
        body, robot_id="test", endpoint="ws://127.0.0.1:0", image_transport=mode
    ) as server:
        with connect(server.endpoint, robot_id="test", image_transport=mode) as client:
            client.reset(SCENE)
            with pytest.raises(ConnectionError):
                client.step(Action(np.zeros(54)))
            assert body.stopped.wait(2)
            assert body.index == 1


def test_daemon_relays_compression_negotiation(tmp_path, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    with RobotDaemon(
        {"mock": RobotInstance("lia_mock")},
        endpoint="ws://127.0.0.1:0",
        image_transport=CODEC,
    ) as daemon:
        with connect(daemon.endpoint, robot_id="mock", image_transport=CODEC) as client:
            assert client.image_transport == CODEC
            client.reset(SCENE)
            client.step(Action(np.zeros(2)))
            client.stop()


@pytest.mark.parametrize("mode", [CODEC, "h264-v1"])
def test_encoding_failure_closes_session_and_releases_reference(monkeypatch, mode):
    original = ImageEncoder.encode
    encoders = []

    def failing(self, value):
        encoders.append(self)
        result = original(self, value)
        if isinstance(value, StepResult):
            raise ValueError("encoder failed after advancing a reference")
        return result

    monkeypatch.setattr(ImageEncoder, "encode", failing)
    body = CameraBody()
    with EmbodimentServer(
        body, robot_id="test", endpoint="ws://127.0.0.1:0", image_transport=mode
    ) as server:
        with connect(server.endpoint, robot_id="test", image_transport=mode) as client:
            client.reset(SCENE)
            with pytest.raises(ConnectionError):
                client.step(Action(np.zeros(54)))
            assert body.stopped.wait(2)
            assert body.index == 1
        deadline = time.monotonic() + 2
        while not encoders[0]._closed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert encoders[0]._closed and not encoders[0]._contexts
        assert client._decoder._closed and not client._decoder._contexts

    assert not encoders[0]._contexts and not client._decoder._contexts


def test_no_implicit_downgrade_or_unnegotiated_encoded_image():
    from lia_robots.rpc.transport import listen

    body = CameraBody()
    encoder = ImageEncoder(body.info.observation_space.cameras)

    def peer(connection):
        hello = unpack(connection.recv())
        with EmbodimentServer(
            body, robot_id="test", endpoint="ws://127.0.0.1:0"
        ) as description_server:
            connection.send(pack(description_server._describe()))
        try:
            request = unpack(connection.recv(timeout=1))
            connection.send(
                pack(
                    {
                        "id": request["id"],
                        "result": encoder.encode(body.get_observation()),
                    }
                )
            )
            connection.recv(timeout=1)
        except Exception:
            pass

    listener, endpoint = listen(peer, "ws://127.0.0.1:0")
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(ValueError, match="negotiation"):
            connect(endpoint, robot_id="test", image_transport=CODEC)
        with connect(endpoint, robot_id="test") as client:
            with pytest.raises(ConnectionError, match="without negotiation"):
                client.reset(SCENE)
    finally:
        listener.shutdown()
        thread.join(2)


def test_raw_serialization_error_keeps_existing_error_reply_contract():
    class InvalidReply(CameraBody):
        def step(self, action):
            return object()

    with EmbodimentServer(
        InvalidReply(), robot_id="test", endpoint="ws://127.0.0.1:0"
    ) as server:
        with connect(server.endpoint, robot_id="test") as client:
            client.reset(SCENE)
            with pytest.raises(TypeError, match="unsupported remote value"):
                client.step(Action(np.zeros(54)))
            assert client.get_observation().images["cam0"].shape == (80, 96, 3)
            client.stop()


def test_h264_negotiation_reports_selected_encoder_and_quality():
    with EmbodimentServer(
        CameraBody(),
        robot_id="test",
        endpoint="ws://127.0.0.1:0",
        image_transport="h264-v1",
        image_encoder="x264",
    ) as server:
        with connect(
            server.endpoint,
            robot_id="test",
            image_transport="h264-v1",
            image_quality=18,
        ) as client:
            assert (
                client.image_transport == "h264-v1" and client.image_encoder == "x264"
            )
            obs = client.reset(SCENE)
            assert obs.images["cam0"].dtype == np.uint8
            result = client.step(Action(np.linspace(0, 1, 54)))
            np.testing.assert_array_equal(
                result.observation.state["joint_pos"], np.linspace(0, 1, 54)
            )
        with pytest.raises(Exception):
            connect(server.endpoint, robot_id="test", image_transport=CODEC)
        with connect(server.endpoint, robot_id="test") as raw:
            assert raw.image_encoder is None
            raw.reset(SCENE)


def test_h264_daemon_forwards_backend_and_options(tmp_path, monkeypatch):
    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    with RobotDaemon(
        {"mock": RobotInstance("lia_mock")},
        endpoint="ws://127.0.0.1:0",
        image_transport="h264-v1",
        image_encoder="x264",
    ) as daemon:
        with connect(
            daemon.endpoint,
            robot_id="mock",
            image_transport="h264-v1",
            image_quality=18,
        ) as client:
            assert client.image_encoder == "x264"
            client.reset(SCENE)
            client.step(Action(np.zeros(2)))


def test_server_close_waits_for_encoder_cleanup(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = ImageEncoder.close

    def delayed_close(self):
        entered.set()
        assert release.wait(5)
        original(self)

    monkeypatch.setattr(ImageEncoder, "close", delayed_close)
    server = EmbodimentServer(
        CameraBody(),
        robot_id="test",
        endpoint="ws://127.0.0.1:0",
        image_transport="h264-v1",
    ).start()
    try:
        with connect(
            server.endpoint, robot_id="test", image_transport="h264-v1"
        ) as client:
            client.reset(SCENE)
        assert entered.wait(2)
        with ThreadPoolExecutor(1) as pool:
            closing = pool.submit(server.close)
            try:
                with pytest.raises(TimeoutError):
                    closing.result(timeout=2.1)
            finally:
                release.set()
            closing.result(timeout=3)
    finally:
        release.set()
        server.close()


def test_client_selects_from_multiple_server_capabilities_without_control():
    from lia_robots.robots.remote import get_image_capabilities

    body = CameraBody()
    with EmbodimentServer(
        body,
        robot_id="test",
        endpoint="ws://127.0.0.1:0",
        image_transports=["raw", CODEC, "h264-v1"],
    ) as server:
        capabilities = get_image_capabilities(server.endpoint, robot_id="test")
        assert [item["codec"] for item in capabilities] == ["raw", CODEC, "h264-v1"]
        h264 = capabilities[-1]
        assert h264["quality"] == {"min": 0, "max": 51}
        assert h264["encoder"] == "x264"
        assert not body.stopped.is_set() and body.index == 0
        assert server.snapshot()["controller"] is None
        with connect(
            server.endpoint, robot_id="test", image_transport=CODEC
        ) as lossless:
            with connect(
                server.endpoint, robot_id="test", image_transport="h264-v1"
            ) as video:
                assert (
                    lossless.image_capabilities
                    == video.image_capabilities
                    == capabilities
                )
                lossless.reset(SCENE)
                assert lossless.get_observation().images["cam0"].dtype == np.uint8
                assert video.get_observation().images["cam0"].dtype == np.uint8
        with connect(server.endpoint, robot_id="test") as raw:
            assert raw.image_transport == "raw"


def test_unavailable_h264_not_advertised_or_selected(monkeypatch):
    from lia_robots.robots.remote import get_image_capabilities
    from lia_robots.rpc import h264_codec

    calls = []

    def unavailable(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("GPU unavailable")

    monkeypatch.setattr(h264_codec, "H264Encoder", unavailable)
    body = CameraBody()
    with EmbodimentServer(
        body,
        robot_id="test",
        endpoint="ws://127.0.0.1:0",
        image_transports=[CODEC, "h264-v1"],
        image_encoder="nvenc",
    ) as server:
        for _ in range(2):
            capabilities = get_image_capabilities(server.endpoint, robot_id="test")
            assert [item["codec"] for item in capabilities] == ["raw", CODEC]
        assert calls == [1]
        with pytest.raises(ValueError, match="available"):
            connect(server.endpoint, robot_id="test", image_transport="h264-v1")
        assert not body.stopped.is_set()
        with connect(server.endpoint, robot_id="test", image_transport=CODEC) as client:
            client.reset(SCENE)


def test_daemon_relays_capabilities_and_client_selection(tmp_path, monkeypatch):
    from lia_robots.robots.remote import get_image_capabilities

    monkeypatch.setenv("LIA_HOME", str(tmp_path))
    with RobotDaemon(
        {"mock": RobotInstance("lia_mock")},
        endpoint="ws://127.0.0.1:0",
        image_transports=[CODEC, "h264-v1"],
    ) as daemon:
        capabilities = get_image_capabilities(daemon.endpoint, robot_id="mock")
        assert {c["codec"] for c in capabilities} == {"raw", CODEC, "h264-v1"}
        for mode in (CODEC, "h264-v1"):
            with connect(
                daemon.endpoint, robot_id="mock", image_transport=mode
            ) as client:
                assert client.image_capabilities == capabilities
                client.reset(SCENE)


@pytest.mark.parametrize("mode", [CODEC, "h264-v1"])
def test_legacy_compressed_hello_still_works(mode):
    from lia_robots.rpc.image_codec import transport_options, ImageDecoder

    with EmbodimentServer(
        CameraBody(),
        robot_id="test",
        endpoint="ws://127.0.0.1:0",
        image_transports=[CODEC, "h264-v1"],
    ) as server:
        with dial(server.endpoint) as wire:
            options = transport_options(mode)
            wire.send(
                pack(
                    {"version": VERSION, "robot_id": "test", "image_transport": options}
                )
            )
            description = unpack(wire.recv(timeout=2))
            assert description["image_transport"] == options
            wire.send(
                pack(
                    {"id": 0, "method": "reset", "args": {"scene": SCENE, "seed": None}}
                )
            )
            result = unpack(wire.recv(timeout=2))["result"]
            decoder = ImageDecoder(
                description["info"].observation_space.cameras, codec=mode
            )
            try:
                assert decoder.decode(result).images["cam0"].shape == (80, 96, 3)
            finally:
                decoder.close()


@pytest.mark.parametrize(
    "selection",
    [
        {"id": 0, "method": "reset", "args": {"scene": SCENE}},
        {
            "image_transport": {
                "codec": "h264-v1",
                "quality": 23,
                "keyframe_interval": 60,
            }
        },
        {"image_transport": {"codec": CODEC, "level": 99, "keyframe_interval": 60}},
    ],
)
def test_invalid_selection_does_not_create_control_session(selection):
    body = CameraBody()
    with EmbodimentServer(
        body, robot_id="test", endpoint="ws://127.0.0.1:0", image_transports=[CODEC]
    ) as server:
        with dial(server.endpoint) as wire:
            wire.send(
                pack(
                    {
                        "version": VERSION,
                        "robot_id": "test",
                        "image_transport": {"negotiate": 1},
                    }
                )
            )
            capabilities = unpack(wire.recv(timeout=2))
            assert len(capabilities["image_capabilities"]) == 2
            wire.send(pack(selection))
            with pytest.raises(Exception):
                wire.recv(timeout=2)
        assert not body.stopped.is_set()
        assert server.snapshot()["controller"] is None


def test_capabilities_validate_ranges_and_supported_pixel_format():
    from lia_robots.rpc.image_negotiation import (
        validate_capabilities,
        select_options,
        capability,
    )
    from lia_robots.rpc.image_codec import transport_options

    raw, h264 = capability("raw", "x264"), capability("h264-v1", "x264")
    with pytest.raises(ValueError):
        validate_capabilities([raw, raw])
    with pytest.raises(ValueError):
        validate_capabilities([h264])
    with pytest.raises(ValueError):
        validate_capabilities([raw, {**h264, "quality": {"min": False, "max": 51}}])
    narrowed = validate_capabilities([raw, {**h264, "quality": {"min": 20, "max": 30}}])
    with pytest.raises(ValueError, match="bounds"):
        select_options(transport_options("h264-v1", quality=18), narrowed)
    with pytest.raises(ValueError):
        validate_capabilities([raw, {**h264, "pixel_format": "yuv444p"}])


@pytest.mark.parametrize("alter", ["identity", "selection", "encoder"])
def test_client_rejects_inconsistent_capability_confirmation(alter):
    from lia_robots.rpc.image_negotiation import capability
    from lia_robots.rpc.transport import listen

    body = CameraBody()

    def peer(connection):
        try:
            unpack(connection.recv(timeout=2))
            connection.send(
                pack(
                    {
                        "version": VERSION,
                        "robot_id": "wrong" if alter == "identity" else "test",
                        "image_capabilities": [
                            capability("raw", "x264"),
                            capability("h264-v1", "x264"),
                        ],
                    }
                )
            )
            selected = unpack(connection.recv(timeout=2))
            with EmbodimentServer(
                body, robot_id="test", endpoint="ws://127.0.0.1:0"
            ) as description_server:
                description = description_server._describe()
            description["image_transport"] = selected["image_transport"]
            description["image_encoder"] = "nvenc" if alter == "encoder" else "x264"
            if alter == "selection":
                description["image_transport"] = {
                    **description["image_transport"],
                    "quality": 1,
                }
            connection.send(pack(description))
        except Exception:
            pass

    listener, endpoint = listen(peer, "ws://127.0.0.1:0")
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(ValueError, match="negotiation"):
            connect(endpoint, robot_id="test", image_transport="h264-v1")
    finally:
        listener.shutdown()
        thread.join(2)


def test_h264_capability_checks_declared_camera_dimensions(monkeypatch):
    from lia_robots.robots.remote import get_image_capabilities
    from lia_robots.rpc.h264_codec import H264Encoder

    probed = []

    def supports_only_large(shape, **options):
        probed.append(shape)
        if shape == (80, 96, 3):
            raise ValueError("backend minimum size")
        return H264Encoder(shape, **options)

    monkeypatch.setattr("lia_robots.rpc.h264_codec.H264Encoder", supports_only_large)
    with EmbodimentServer(
        CameraBody(),
        robot_id="test",
        endpoint="ws://127.0.0.1:0",
        image_transports=["h264-v1"],
    ) as server:
        capabilities = get_image_capabilities(server.endpoint, robot_id="test")
        assert capabilities == [{"codec": "raw"}]
        assert probed == [(80, 96, 3)]

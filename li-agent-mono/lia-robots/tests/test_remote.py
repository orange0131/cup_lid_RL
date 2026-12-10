from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import os
import signal
import threading
import time

import numpy as np
import pytest

msgpack = pytest.importorskip("msgpack")
pytest.importorskip("websockets.sync.server")
from inspect_robots.conformance import assert_embodiment_conformant
from inspect_robots.errors import EmbodimentFault, SafetyAbort
from inspect_robots.scene import Scene, Target
from inspect_robots.types import Action, Observation, StepResult

from lia_robots.core.embodiment import NativeStream
from lia_robots.daemon import EmbodimentServer
from lia_robots.robots.remote import ControlBusyError, connect
from lia_robots.rpc.codec import pack, unpack
from lia_robots.robots.mock import MockEmbodiment

SCENE = Scene(
    "s", "hold", Target("pose", {"position": [0, 1, 2]}), metadata={"tuple": (1, 2)}
)


def eventually(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.01)


@pytest.fixture(params=["unix", "ws"])
def remote(request, tmp_path):
    endpoint = (
        f"unix://{tmp_path}/robot.sock"
        if request.param == "unix"
        else "ws://127.0.0.1:0"
    )
    body = MockEmbodiment(
        command_inputs={
            "teleop": NativeStream("ros2", "/teleop", "sensor_msgs/msg/JointState")
        }
    )
    body.hold_tolerances = {"shoulder": 1e-6, "elbow": 0.01}
    with EmbodimentServer(
        body, robot_id="test", endpoint=endpoint, heartbeat_s=0.1
    ) as server:
        with connect(server.endpoint, robot_id="test", heartbeat_s=0.1) as client:
            yield body, server, client


def test_binary_round_trip_preserves_images_state_scene_and_model():
    image = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)[:, ::-1]
    obs = Observation(
        images={"cam": image},
        state={"joint_pos": np.array([0.1, 0.2])},
        image_times={"cam": 123.5},
        state_time=123.6,
        extra={"notes": (True, None)},
    )
    model = MockEmbodiment().model
    decoded = unpack(
        pack(
            {
                "result": StepResult(
                    obs, reward=1.0, terminated=True, info={"ok": True}
                ),
                "scene": SCENE,
                "model": model,
                "info": MockEmbodiment().info,
            }
        )
    )
    assert decoded["scene"] == SCENE
    assert decoded["model"].digest == model.digest
    assert decoded["info"].capabilities == MockEmbodiment().info.capabilities
    result = decoded["result"]
    assert result.terminated and result.reward == 1.0 and result.info == {"ok": True}
    np.testing.assert_array_equal(result.observation.images["cam"], image)
    assert result.observation.images["cam"].dtype == np.uint8
    assert result.observation.image_times == {"cam": 123.5}


def test_codec_rejects_executable_and_malformed_values():
    with pytest.raises(TypeError):
        pack(lambda: None)
    with pytest.raises(ValueError):
        pack(np.array([object()]))
    for dtype, shape, data in [
        ("O", [1], b"12345678"),
        ("<f8", [999999999], b""),
        ("u1", [-1], b""),
    ]:
        wire = msgpack.packb(msgpack.ExtType(1, pack([dtype, shape, data])))
        with pytest.raises(ValueError):
            unpack(wire)


def test_remote_is_an_embodiment_with_matching_descriptors(remote):
    body, _, client = remote
    assert client.model.digest == body.model.digest
    assert client.info.action_space.semantics == body.info.action_space.semantics
    assert client.command_inputs == body.command_inputs
    assert client.hold_tolerances == body.hold_tolerances
    with pytest.raises(RuntimeError):
        _ = client.clock
    assert_embodiment_conformant(client.info)
    assert client.reset(SCENE).state["joint_pos"].shape == (2,)


def test_control_is_exclusive_and_observer_close_is_harmless(remote):
    body, server, client = remote
    observer = connect(server.endpoint, robot_id="test")
    client.reset(SCENE)
    with pytest.raises(ControlBusyError):
        observer.reset(SCENE)
    with pytest.raises(ControlBusyError):
        observer.stop()
    observer.close()
    result = client.step(Action(np.array([0.1, 0.1])))
    assert result.observation.state_time > 0
    client.close()
    with connect(server.endpoint, robot_id="test") as successor:
        successor.reset(SCENE)


def test_observer_reads_without_control_and_does_not_change_target(remote):
    body, server, client = remote
    with connect(server.endpoint, robot_id="test") as observer:
        with pytest.raises(RuntimeError, match="reset"):
            observer.get_observation()
        client.reset(SCENE)
        owner = server.snapshot()["controller"]
        deadline = body._hold_at_ns
        for _ in range(3):
            obs = observer.get_observation()
            assert obs.instruction == SCENE.instruction
            np.testing.assert_array_equal(obs.state["joint_pos"], np.zeros(2))
        assert server.snapshot()["controller"] == owner
        assert body._hold_at_ns == deadline
        client.route("teleop")
        assert observer.get_observation().state_time > 0
        assert body._route == "teleop"
    assert body._route == "teleop"


def test_get_observation_does_not_wait_for_a_paced_step(remote):
    body, _, client = remote
    client.reset(SCENE)
    entered, release = threading.Event(), threading.Event()

    def wait():
        entered.set()
        assert release.wait(3)

    body._pacer.wait = wait
    with ThreadPoolExecutor(2) as pool:
        step = pool.submit(client.step, Action(np.ones(2)))
        assert entered.wait(1)
        try:
            obs = pool.submit(client.get_observation).result(0.5)
            assert obs.state["joint_pos"].shape == (2,)
            assert not step.done()
            client.stop()
        finally:
            release.set()
        with pytest.raises(SafetyAbort):
            step.result(2)


def test_reset_cannot_overlap_observation_reads(remote):
    body, server, client = remote
    client.reset(SCENE)
    original = body.get_observation
    entered, release = threading.Event(), threading.Event()

    def read():
        entered.set()
        assert release.wait(3)
        return original()

    body.get_observation = read
    with (
        connect(server.endpoint, robot_id="test") as observer,
        ThreadPoolExecutor(1) as pool,
    ):
        reading = pool.submit(observer.get_observation)
        assert entered.wait(1)
        try:
            with pytest.raises(ControlBusyError):
                client.reset(SCENE)
        finally:
            release.set()
        assert reading.result(2).instruction == SCENE.instruction
    eventually(lambda: server._observing == 0)
    body.get_observation = original
    client.reset(SCENE)


def test_observation_is_unavailable_during_and_after_failed_reset(remote):
    body, server, client = remote
    client.reset(SCENE)
    entered, release = threading.Event(), threading.Event()

    def reset(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        raise RuntimeError("reset failed")

    body.reset = reset
    with (
        connect(server.endpoint, robot_id="test") as observer,
        ThreadPoolExecutor(1) as pool,
    ):
        resetting = pool.submit(client.reset, SCENE)
        assert entered.wait(1)
        try:
            with pytest.raises(RuntimeError, match="reset"):
                observer.get_observation()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="reset failed"):
            resetting.result(2)
        with pytest.raises(RuntimeError, match="reset"):
            observer.get_observation()


def test_remote_clock_route_and_typed_errors(remote):
    _, _, client = remote
    with pytest.raises(SafetyAbort):
        client.step(Action(np.zeros(2)))
    client.reset(SCENE)
    now = client.clock.now_ns()
    assert client.clock.wait_until(now + 10_000_000, timeout_s=0.2)
    with pytest.raises(TimeoutError):
        client.clock.wait_until(now + 10_000_000_000, timeout_s=0.01)
    client.route("teleop")
    with pytest.raises(SafetyAbort):
        client.step(Action(np.zeros(2)))
    client.route(None)
    with pytest.raises(ValueError):
        client.step(Action(np.array([99.0, 0.0])))
    client.stop()


def test_disconnect_stops_routed_control(remote):
    body, server, client = remote
    client.reset(SCENE)
    client.route("teleop")
    client._disconnect()
    eventually(lambda: body._route is None and server._owner is None)


def test_stop_failure_blocks_takeover_until_confirmed(remote):
    body, server, client = remote
    client.reset(SCENE)
    body.stops_confirm = False
    with pytest.raises(EmbodimentFault):
        client.close()
    eventually(lambda: server._owner is None)
    with connect(server.endpoint, robot_id="test") as other:
        with pytest.raises(EmbodimentFault):
            other.reset(SCENE)
        body.stops_confirm = True
        other.stop()
        other.reset(SCENE)


def test_stop_preempts_a_blocked_step_and_prevents_takeover(remote):
    body, server, client = remote
    entered, release = threading.Event(), threading.Event()
    original = body.step

    def blocked(action):
        entered.set()
        release.wait(3)
        return original(action)

    body.step = blocked
    client.reset(SCENE)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(client.step, Action(np.ones(2)))
        assert entered.wait(1)
        started = time.monotonic()
        client.stop()
        assert time.monotonic() - started < 0.5
        client.close()
        with connect(server.endpoint, robot_id="test") as other:
            with pytest.raises(ControlBusyError):
                other.reset(SCENE)
            release.set()
            with pytest.raises((SafetyAbort, ConnectionError)):
                future.result(2)
            eventually(lambda: server._owner is None)
            np.testing.assert_array_equal(body._target, np.zeros(2))
            other.reset(SCENE)


def test_timeout_disconnects_and_does_not_replay(remote):
    body, server, client = remote
    client.reset(SCENE)
    client._timeout_s = 0.02
    with pytest.raises(TimeoutError, match="outcome is unknown"):
        client.step(Action(np.ones(2)))
    eventually(lambda: server._owner is None)
    with pytest.raises(ConnectionError):
        client.step(Action(np.ones(2)))


def test_malformed_reply_closes_transport_and_stops_route(remote):
    body, server, client = remote
    client.reset(SCENE)
    client.route("teleop")
    next(iter(server._connections)).send(b"invalid msgpack")
    eventually(lambda: client._closed and body._route is None and server._owner is None)
    client.close()


def test_session_close_cancels_clock_waits(remote):
    _, server, client = remote
    client.reset(SCENE)
    with ThreadPoolExecutor(4) as pool:
        until = client.clock.now_ns() + 60_000_000_000
        waits = [
            pool.submit(client.clock.wait_until, until, timeout_s=60) for _ in range(4)
        ]
        eventually(lambda: server._read_slots._value == 0)
        client.close()
        for wait in waits:
            with pytest.raises(ConnectionError):
                wait.result(2)
    eventually(lambda: server._read_slots._value == 4)
    with connect(server.endpoint, robot_id="test") as other:
        other.reset(SCENE)
        assert other.clock.now_ns() > 0


def test_observer_close_is_not_queued_behind_clock_waits(remote):
    _, server, client = remote
    client.reset(SCENE)
    with (
        connect(server.endpoint, robot_id="test") as observer,
        ThreadPoolExecutor(4) as pool,
    ):
        until = client.clock.now_ns() + 60_000_000_000
        waits = [
            pool.submit(
                observer._call, "wait_until", {"time_ns": until, "timeout_s": 60}
            )
            for _ in range(4)
        ]
        eventually(lambda: server._read_slots._value == 0)
        started = time.monotonic()
        observer.close()
        assert time.monotonic() - started < 0.5
        for wait in waits:
            with pytest.raises(ConnectionError):
                wait.result(2)
    assert client.step(Action(np.zeros(2))).observation.state_time > 0


def test_cancelled_reset_does_not_run_setup(tmp_path):
    from lia_robots.robots.franka_wuji import franka_wuji

    body = franka_wuji(robot_id="test")
    effects = []
    body._setup = lambda *_: effects.append("reset")
    body._connect = lambda: effects.append("connect")
    original = body.reset
    entered, release = threading.Event(), threading.Event()

    def delayed(*args, **kwargs):
        entered.set()
        release.wait(2)
        return original(*args, **kwargs)

    body.reset = delayed
    with EmbodimentServer(
        body, robot_id="test", endpoint=f"unix://{tmp_path}/reset.sock"
    ) as server:
        with (
            connect(server.endpoint, robot_id="test") as client,
            ThreadPoolExecutor(1) as pool,
        ):
            reset = pool.submit(client.reset, SCENE)
            assert entered.wait(1)
            client.stop()
            release.set()
            with pytest.raises(SafetyAbort):
                reset.result(1)
    assert effects == []


def _frozen_controller(endpoint, ready):
    with connect(endpoint, robot_id="test", heartbeat_s=0.05) as body:
        body.reset(SCENE)
        body.route("teleop")
        ready.send(True)
        time.sleep(10)


def test_heartbeat_loss_stops_a_frozen_client(remote):
    body, server, _ = remote
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_frozen_controller, args=(server.endpoint, writer))
    process.start()
    writer.close()
    try:
        assert reader.poll(3) and reader.recv()
        assert body._route == "teleop"
        os.kill(process.pid, signal.SIGSTOP)
        eventually(lambda: body._route is None and server._owner is None)
    finally:
        os.kill(process.pid, signal.SIGCONT)
        process.terminate()
        process.join(3)
        reader.close()


def test_websocket_authentication_and_tls(tmp_path):
    import ssl
    import subprocess
    from websockets.exceptions import InvalidStatus

    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost",
        ],
        check=True,
        capture_output=True,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    trusted = ssl.create_default_context(cafile=str(cert))
    with EmbodimentServer(
        MockEmbodiment(),
        robot_id="test",
        endpoint="wss://localhost:0",
        ssl_context=context,
        token="test-secret",
    ) as server:
        with pytest.raises(InvalidStatus):
            connect(
                server.endpoint, robot_id="test", ssl_context=trusted, token="wrong"
            )
        with connect(
            server.endpoint, robot_id="test", ssl_context=trusted, token="test-secret"
        ) as body:
            assert body.reset(SCENE).state_time > 0

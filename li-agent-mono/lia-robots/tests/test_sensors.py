from contextlib import ExitStack
from types import SimpleNamespace
import uuid

import numpy as np
import pytest
from geometry_msgs.msg import WrenchStamped
from inspect_robots.errors import EmbodimentFault
from inspect_robots.types import Action
from sensor_msgs.msg import Image

from lia_robots.core.ros import image_message
from lia_robots.daemon import EmbodimentServer, RobotDaemon, RobotInstance
from lia_robots.robots.devices import sharpa
from lia_robots.robots.franka_sharpa import franka_sharpa
from lia_robots.robots.franka_wuji import franka_wuji
from lia_robots.robots.franka_lsharpa_rg20 import franka_lsharpa_rg20
from lia_robots.robots.remote import connect
from lia_robots.robots.sensors import ImageSensor, WrenchSensor
from test_dual_franka import FakeDevices, SCENE, _topics


def attach(sensor, message, now_ns=2_000_000_123):
    ros = SimpleNamespace(
        clock=SimpleNamespace(id="test-clock", now_ns=lambda: now_ns),
        subscribe=lambda stream, callback: callback(message),
    )
    sensor.open(ros)
    return sensor.sample()


def test_latest_sample_identity_survives_reads_but_not_new_deliveries_or_reset():
    message = image_message(
        np.zeros((2, 3, 3), np.uint8),
        encoding="rgb8",
        frame="camera",
        stamp_ns=2_000_000_123,
    )
    sensor = ImageSensor("/image", 2, 3)
    first = attach(sensor, message)[1]["sample_id"]
    assert sensor.sample()[1]["sample_id"] == first
    second = attach(sensor, message)[1]["sample_id"]
    assert second != first
    sensor.forget()
    assert sensor.missing()
    third = attach(sensor, message)[1]["sample_id"]
    assert third not in {first, second}
    assert attach(ImageSensor("/image", 2, 3), message)[1]["sample_id"] not in {
        first,
        second,
        third,
    }


def test_sample_identity_stays_with_message_during_callback_update(monkeypatch):
    callbacks = []
    sensor = ImageSensor("/image", 2, 3)
    sensor.open(
        SimpleNamespace(
            subscribe=lambda stream, callback: callbacks.append(callback),
            clock=SimpleNamespace(id="test-clock"),
        )
    )
    old = image_message(
        np.zeros((2, 3, 3), np.uint8), encoding="rgb8", frame="camera", stamp_ns=10
    )
    new = image_message(
        np.ones((2, 3, 3), np.uint8), encoding="rgb8", frame="camera", stamp_ns=20
    )
    callbacks[0](old)
    first_id = sensor.sample()[1]["sample_id"]
    decode = sensor.decode

    def replacing(message):
        callbacks[0](new)
        return decode(message)

    monkeypatch.setattr(sensor, "decode", replacing)
    pixels, metadata = sensor.sample()
    assert not pixels.any() and metadata["stamp_ns"] == 10
    assert metadata["sample_id"] == first_id
    monkeypatch.setattr(sensor, "decode", decode)
    pixels, metadata = sensor.sample()
    assert pixels.all() and metadata["stamp_ns"] == 20
    assert metadata["sample_id"] != first_id


@pytest.mark.parametrize(
    "encoding,dtype,values",
    [
        ("16UC1", np.uint16, [0, 256, 65535, 1000, 2000, 3000]),
        ("32FC1", np.float32, [0, 0.125, np.nan, np.inf, -np.inf, 10]),
        ("mono8", np.uint8, [0, 1, 2, 3, 254, 255]),
    ],
)
def test_image_storage_preserves_values_padding_endianness_and_source_time(
    encoding, dtype, values
):
    pixels = np.array(values, dtype=dtype).reshape(2, 3, 1)
    message = image_message(
        pixels, encoding=encoding, stamp_ns=2_000_000_123, frame="tip"
    )
    encoded = pixels.astype(np.dtype(dtype).newbyteorder(">"))
    message.is_bigendian = True
    message.step += 2
    message.data = b"".join(row.tobytes() + b"\0\0" for row in encoded)
    sensor = ImageSensor(
        "/image",
        2,
        3,
        kind="tactile" if dtype == np.uint8 else "depth",
        encoding=encoding,
    )
    result, metadata = attach(sensor, message)
    np.testing.assert_array_equal(result, pixels)
    assert result.dtype == dtype and result.flags.c_contiguous
    assert metadata["stamp_ns"] == 2_000_000_123 and metadata["frame_id"] == "tip"
    assert (
        metadata["timestamp_source"] == "publisher"
        and metadata["clock_id"] == "test-clock"
    )
    message.data = bytes(len(message.data))
    np.testing.assert_array_equal(result, pixels)


def wrench():
    message = WrenchStamped()
    message.header.frame_id = "thumb"
    message.header.stamp.sec = 2
    message.header.stamp.nanosec = 123
    for vector, values in (
        (message.wrench.force, [1.0, -2.0, 3.0]),
        (message.wrench.torque, [0.1, -0.2, 0.3]),
    ):
        vector.x, vector.y, vector.z = values
    return message


def test_wrench_has_frame_units_order_and_independent_snapshot():
    message = wrench()
    values, metadata = attach(WrenchSensor("/wrench", frame_id="thumb"), message)
    np.testing.assert_array_equal(values, [1, -2, 3, 0.1, -0.2, 0.3])
    assert values.dtype == np.float64
    assert metadata["unit"] == "N,N,N,N*m,N*m,N*m"
    message.wrench.force.x = 99.0
    assert values[0] == 1.0


@pytest.mark.parametrize(
    "fault,match",
    [
        ("missing_frame", "coordinate frame"),
        ("wrong_frame", "does not match"),
        ("stale", "source time"),
        ("future", "source time"),
        ("nan", "finite"),
        ("negative_stamp", "timestamp"),
    ],
)
def test_wrench_rejects_invalid_measurements(fault, match):
    message = wrench()
    options = {}
    now = 2_000_000_123
    if fault == "missing_frame":
        message.header.frame_id = ""
    elif fault == "wrong_frame":
        options["frame_id"] = "other"
    elif fault in ("stale", "future"):
        options["max_age_s"] = 0.1
        now += 10**9 if fault == "stale" else -(10**9)
    elif fault == "nan":
        message.wrench.force.x = float("nan")
    else:
        message.header.stamp.sec = -1
    with pytest.raises(ValueError, match=match):
        attach(WrenchSensor("/wrench", **options), message, now)


@pytest.mark.parametrize("factory", [franka_sharpa, franka_wuji, franka_lsharpa_rg20])
def test_sensor_configuration_declares_spaces_without_changing_actions(factory):
    body = factory(
        robot_id="test",
        sensors={
            "depth": dict(
                kind="depth", topic="/depth", height=2, width=3, encoding="16UC1"
            ),
            "raw": dict(
                kind="tactile", topic="/raw", height=2, width=3, encoding="mono8"
            ),
            "wrench": dict(kind="wrench", topic="/wrench"),
        },
    )
    fields = {field.key: field for field in body.info.observation_space.state.fields}
    assert fields["depth"].dtype == "uint16" and fields["depth"].shape == (2, 3, 1)
    assert fields["wrench"].shape == (6,) and fields["wrench"].dtype == "float64"
    assert body.info.observation_space.cameras[0].channels == 1
    assert (
        body.info.action_space.shape == factory(robot_id="test").info.action_space.shape
    )
    assert (
        body.native_streams["wrench"].message_type == "geometry_msgs/msg/WrenchStamped"
    )


def sensor_observations(transport, tmp_path):
    prefix = "/sensors_" + uuid.uuid4().hex[:8]
    topics = _topics(prefix)
    samples = {
        "depth": (
            "16UC1",
            np.array([0, 256, 65535, 1000, 2000, 3000], np.uint16).reshape(2, 3, 1),
        ),
        "metric_depth": (
            "32FC1",
            np.array([0, 0.125, np.nan, np.inf, 1, 2], np.float32).reshape(2, 3, 1),
        ),
        "raw": ("mono8", np.arange(6, dtype=np.uint8).reshape(2, 3, 1)),
        "deformation": ("mono8", np.full((2, 3, 1), 42, np.uint8)),
    }
    sensors = {
        key: dict(
            kind="depth" if "depth" in key else "tactile",
            topic=f"{prefix}/{key}",
            height=2,
            width=3,
            encoding=encoding,
            frame_id="thumb",
        )
        for key, (encoding, _) in samples.items()
    }
    sensors["wrench"] = dict(kind="wrench", topic=f"{prefix}/wrench", frame_id="thumb")
    body = franka_sharpa(
        robot_id="sensors",
        sensors=sensors,
        startup_timeout_s=5.0,
        control_hz=20.0,
        **topics,
    )
    with ExitStack() as stack:
        devices = FakeDevices(
            topics, {"left_hand": sharpa("left"), "right_hand": sharpa("right")}
        )
        stack.callback(devices.close)
        publishers = {
            key: devices.ros.node.create_publisher(Image, sensors[key]["topic"], 10)
            for key in samples
        }
        force = devices.ros.node.create_publisher(
            WrenchStamped, sensors["wrench"]["topic"], 10
        )

        def publish():
            now = devices.ros.clock.now_ns()
            for index, (key, (encoding, pixels)) in enumerate(samples.items()):
                publishers[key].publish(
                    image_message(
                        pixels, encoding=encoding, stamp_ns=now - index, frame="thumb"
                    )
                )
            message = wrench()
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(
                now - 4, 10**9
            )
            force.publish(message)

        devices.ros.node.create_timer(0.02, publish)
        if transport == "local":
            client = body
            stack.callback(body.close)
        elif transport == "worker":
            instance = RobotInstance(
                "franka_sharpa",
                overrides=dict(
                    robot_id="sensors",
                    sensors=sensors,
                    startup_timeout_s=5.0,
                    control_hz=20.0,
                    **topics,
                ),
            )
            daemon = stack.enter_context(
                RobotDaemon(
                    {"sensors": instance}, endpoint=f"unix://{tmp_path}/robotd.sock"
                )
            )
            client = stack.enter_context(connect(daemon.endpoint, robot_id="sensors"))
        else:
            endpoint = (
                f"unix://{tmp_path}/robot.sock"
                if transport == "unix"
                else "ws://127.0.0.1:0"
            )
            server = stack.enter_context(
                EmbodimentServer(body, robot_id="sensors", endpoint=endpoint)
            )
            client = stack.enter_context(connect(server.endpoint, robot_id="sensors"))
        observations = [
            client.reset(SCENE),
            client.get_observation(),
            client.step(Action(devices.target())).observation,
        ]
        for observation in observations:
            for key, (_, expected) in samples.items():
                actual = (
                    observation.state[key]
                    if "depth" in key
                    else observation.images[key]
                )
                np.testing.assert_array_equal(actual, expected)
                assert actual.dtype == expected.dtype
                meta = observation.extra["sensors"][key]
                assert type(meta["stamp_ns"]) is int and meta["frame_id"] == "thumb"
                assert isinstance(meta["sample_id"], str) and meta["sample_id"]
            np.testing.assert_array_equal(
                observation.state["wrench"], [1, -2, 3, 0.1, -0.2, 0.3]
            )
            assert set(observation.images) == {"raw", "deformation"}
            assert set(observation.image_times) == {"raw", "deformation"}
        np.testing.assert_array_equal(
            observations[0].state["joint_pos"], devices.target()
        )
        return observations, client.model


@pytest.mark.parametrize("transport", ["local", "unix", "ws", "worker"])
def test_reset_read_and_step_deliver_all_modalities_locally_and_remotely(
    transport, tmp_path
):
    sensor_observations(transport, tmp_path)


def test_ros_worker_observations_roundtrip_through_recorder(tmp_path):
    recording = pytest.importorskip("lia_workbench")
    from lia_workbench.integrations.inspect import (
        observation_data,
        observation_from_data,
    )

    observations, _ = sensor_observations("worker", tmp_path)
    run = recording.init(project="sensors", dir=tmp_path)
    try:
        for observation in observations:
            recording.log(observation_data(observation))
    finally:
        recording.finish()
    saved = [
        observation_from_data(record.data)
        for record in recording.read_records(run.path)
    ]
    assert len(saved) == len(observations)
    for actual, expected in zip(saved, observations, strict=True):
        assert (
            actual.extra == expected.extra
            and actual.image_times == expected.image_times
        )
        assert (
            actual.state_time == expected.state_time
            and actual.instruction == expected.instruction
        )
        for field in ("images", "state"):
            assert getattr(actual, field).keys() == getattr(expected, field).keys()
            for key, value in getattr(expected, field).items():
                restored = getattr(actual, field)[key]
                np.testing.assert_array_equal(restored, value)
                assert restored.dtype == value.dtype


def test_configured_sensor_must_publish_before_reset_completes():
    prefix = "/missing_sensor_" + uuid.uuid4().hex[:8]
    topics = _topics(prefix)
    body = franka_sharpa(
        robot_id="missing-sensor",
        startup_timeout_s=0.2,
        **topics,
        sensors={"wrench": dict(kind="wrench", topic=prefix + "/wrench")},
    )
    devices = FakeDevices(
        topics, {"left_hand": sharpa("left"), "right_hand": sharpa("right")}
    )
    try:
        with pytest.raises(TimeoutError, match=prefix + "/wrench"):
            body.reset(SCENE)
    finally:
        body.close()
        devices.close()


def test_malformed_sensor_latches_embodiment_fault():
    prefix = "/bad_sensor_" + uuid.uuid4().hex[:8]
    topics = _topics(prefix)
    body = franka_sharpa(
        robot_id="bad-sensor",
        startup_timeout_s=3.0,
        **topics,
        sensors={
            "depth": dict(
                kind="depth",
                topic=prefix + "/image",
                height=2,
                width=3,
                encoding="16UC1",
            )
        },
    )
    devices = FakeDevices(
        topics,
        {"left_hand": sharpa("left"), "right_hand": sharpa("right")},
        camera=(prefix + "/image", np.zeros((2, 3, 3), np.uint8)),
    )
    try:
        with pytest.raises(EmbodimentFault, match="encoding"):
            body.reset(SCENE)
        with pytest.raises(EmbodimentFault, match="encoding"):
            body.step(Action(devices.target()))
    finally:
        body.close()
        devices.close()

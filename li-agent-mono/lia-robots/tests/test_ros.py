import threading
import time
import uuid

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("inspect_robots")

from builtin_interfaces.msg import Time  # noqa: E402
from rosgraph_msgs.msg import Clock as ClockMessage  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from lia_robots.core.embodiment import Chain, Model, NativeStream  # noqa: E402
from lia_robots.core.ros import Ros, image_array, image_message  # noqa: E402
from lia_robots.core.ros_telemetry import Telemetry  # noqa: E402


def _name():
    return f"lia_test_{uuid.uuid4().hex[:8]}"


def _until(predicate, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def test_system_clock_reaches_target():
    with Ros(_name()) as ros:
        target = ros.clock.now_ns() + 20_000_000
        assert ros.clock.wait_until(target, timeout_s=1.0)
        assert ros.clock.now_ns() >= target


def test_stalled_sim_clock_times_out_on_wall_time():
    with Ros(_name(), use_sim_time=True) as ros:
        assert ros.clock.id == "ros_sim"
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            ros.clock.wait_until(10**9, timeout_s=0.2)
        assert time.monotonic() - started < 1.0


def test_sim_clock_rewind_ends_wait():
    with Ros(_name(), use_sim_time=True) as ros:
        clock_publisher = ros.node.create_publisher(ClockMessage, "/clock", 10)
        _until(lambda: clock_publisher.get_subscription_count() > 0)
        clock_publisher.publish(ClockMessage(clock=Time(sec=10)))
        _until(lambda: ros.clock.now_ns() == 10 * 10**9)
        result = []
        waiter = threading.Thread(
            target=lambda: result.append(
                ros.clock.wait_until(20 * 10**9, timeout_s=5.0)
            )
        )
        waiter.start()
        time.sleep(0.05)
        clock_publisher.publish(ClockMessage(clock=Time(sec=1)))
        waiter.join(timeout=5.0)
        assert result == [False]


@pytest.mark.parametrize(
    "encoding,image",
    [
        ("rgb8", np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)),
        ("16UC1", np.arange(4 * 5, dtype=np.uint16).reshape(4, 5)),
        ("32FC1", np.linspace(0, 1, 20, dtype=np.float32).reshape(4, 5, 1)),
    ],
)
def test_image_round_trip(encoding, image):
    message = image_message(
        image, encoding=encoding, stamp_ns=1_500_000_000, frame="cam0_optical"
    )
    assert (message.header.stamp.sec, message.header.stamp.nanosec) == (1, 500_000_000)
    np.testing.assert_array_equal(image_array(message), image.reshape(4, 5, -1))


def test_image_array_skips_row_padding():
    message = image_message(
        np.zeros((2, 3, 3), np.uint8), encoding="rgb8", stamp_ns=0, frame="f"
    )
    padded = bytearray()
    for row in range(2):
        padded += bytes(message.data[row * 9 : (row + 1) * 9]) + b"\xff" * 3
    message.step, message.data = 12, bytes(padded)
    assert image_array(message).shape == (2, 3, 3) and not image_array(message).any()


def test_image_message_rejects_mismatched_layout():
    with pytest.raises(ValueError):
        image_message(
            np.zeros((4, 5), np.uint8), encoding="rgb8", stamp_ns=0, frame="f"
        )


def test_telemetry_latches_model_and_carries_native_streams():
    model = Model(
        '<robot name="test"/>', (Chain("arm", "base", "tip", ("j1",), ("joint1",)),)
    )
    namespace = f"/{_name()}"
    with Ros(_name()) as publisher_side, Ros(_name()) as subscriber_side:
        telemetry = Telemetry(publisher_side, model, namespace=namespace)
        stream = telemetry.advertise("cam0/image_raw", "sensor_msgs/msg/Image")
        assert telemetry.native_streams == {"cam0/image_raw": stream}

        from rclpy.qos import DurabilityPolicy, QoSProfile

        descriptions = []
        subscriber_side.node.create_subscription(
            String,
            f"{namespace}/robot_description",
            lambda message: descriptions.append(message.data),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        _until(lambda: descriptions)
        assert descriptions == [model.urdf]

        frames = []
        subscriber_side.subscribe(stream, frames.append)
        image = np.full((2, 3, 3), 7, np.uint8)
        _until(
            lambda: telemetry._publishers["cam0/image_raw"].get_subscription_count() > 0
        )
        _until(
            lambda: (
                telemetry.publish(
                    "cam0/image_raw",
                    image_message(
                        image, encoding="rgb8", stamp_ns=42, frame="cam0_optical"
                    ),
                ),
                frames,
            )[1]
        )
        np.testing.assert_array_equal(image_array(frames[0]), image)
        assert frames[0].header.frame_id == "cam0_optical"
        telemetry.close()


def test_subscribe_refuses_other_protocols():
    with Ros(_name()) as ros:
        with pytest.raises(ValueError):
            ros.subscribe(NativeStream("zenoh", "cam0", "image"), lambda _: None)


def test_close_destroys_actions_with_the_node():
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionClient, ActionServer

    ros = Ros(_name())
    client = ActionClient(ros.node, FollowJointTrajectory, "/lia_test/jtc")
    server = ActionServer(
        ros.node, FollowJointTrajectory, "/lia_test/jtc", lambda handle: None
    )
    ros.close()
    assert not {client, server} & set(ros.node.waitables)

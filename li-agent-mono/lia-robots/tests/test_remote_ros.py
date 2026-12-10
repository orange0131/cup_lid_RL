import uuid

import numpy as np
import pytest

pytest.importorskip("rclpy")
pytest.importorskip("msgpack")
pytest.importorskip("websockets.sync.server")

from inspect_robots.errors import SafetyAbort
from inspect_robots.scene import Scene
from inspect_robots.types import Action
from sensor_msgs.msg import JointState

from lia_robots.core.lock import DeviceLockedError
from lia_robots.robots.remote import connect
from lia_robots.daemon import DaemonClient, RobotDaemon, RobotInstance
from lia_robots.robots.devices import G20Slots, sharpa, wuji
from lia_robots.robots.franka_wuji import franka_wuji
from test_dual_franka import FakeDevices, _topics, _until


@pytest.mark.parametrize(
    "robot_type,dims,hands",
    [
        ("franka_wuji", 54, {"left_hand": wuji("left"), "right_hand": wuji("right")}),
        (
            "franka_sharpa",
            58,
            {"left_hand": sharpa("left"), "right_hand": sharpa("right")},
        ),
        (
            "franka_lsharpa_rg20",
            52,
            {"left_hand": sharpa("left"), "right_hand": G20Slots("right")},
        ),
    ],
)
@pytest.mark.parametrize("transport", ["unix", "ws"])
def test_real_embodiment_worker_uses_its_device_protocol(
    robot_type, dims, hands, transport, tmp_path
):
    prefix = f"/remote_{uuid.uuid4().hex[:8]}"
    topics = _topics(prefix, info=robot_type == "franka_lsharpa_rg20")
    image = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    camera = f"{prefix}/cam"
    devices = FakeDevices(topics, hands, camera=(camera, image))
    instance = RobotInstance(
        robot_type,
        overrides=dict(
            robot_id="lab",
            control_hz=20.0,
            startup_timeout_s=6.0,
            device_ids={"left_arm": prefix},
            cameras={"cam0": {"topic": camera, "height": 4, "width": 6}},
            command_inputs={
                "teleop": {
                    "address": f"{prefix}/teleop",
                    "message_type": "sensor_msgs/msg/JointState",
                }
            },
            **topics,
        ),
    )
    endpoint = (
        f"unix://{tmp_path}/robotd.sock" if transport == "unix" else "ws://127.0.0.1:0"
    )
    try:
        with RobotDaemon({"hosted_lab": instance}, endpoint=endpoint) as daemon:
            with connect(daemon.endpoint, robot_id="hosted_lab") as body:
                assert body.info.environment_id == "lab"
                assert body.info.action_space.shape == (dims,)
                assert (
                    body.model.chains[0].joints
                    == body.info.action_space.semantics.dim_labels[:7]
                )
                observation = body.reset(Scene("s", "hold"))
                management = DaemonClient(daemon.endpoint)
                clients = management.request("client.list", robot_id="hosted_lab")
                assert len(clients) == 1 and clients[0]["has_control"]
                assert clients[0]["robot_id"] == "hosted_lab"
                assert management.request("route.list", robot_id="hosted_lab") == [
                    {
                        "client_session": clients[0]["session_id"],
                        "robot_id": "hosted_lab",
                    }
                ]
                np.testing.assert_allclose(
                    observation.state["joint_pos"], devices.target()
                )
                np.testing.assert_array_equal(
                    observation.images["cam0"], image[..., ::-1]
                )
                assert observation.image_times["cam0"] > 0 and body.clock.now_ns() > 0
                rival = franka_wuji(robot_id="rival", device_ids={"left_arm": prefix})
                try:
                    with pytest.raises(DeviceLockedError):
                        rival.reset(Scene("s", "hold"))
                finally:
                    rival.close()
                target = devices.target()
                target[0] += 0.05
                body.step(Action(target))
                _until(lambda: abs(devices.positions["left_arm"][0] - target[0]) < 1e-6)
                body.route("teleop")
                with pytest.raises(SafetyAbort):
                    body.step(Action(target))
                publisher = devices.ros.node.create_publisher(
                    JointState, f"{prefix}/teleop", 10
                )
                wanted = (hands["left_hand"].lower + hands["left_hand"].upper) / 4
                message = JointState(
                    name=list(hands["left_hand"].joints), position=wanted.tolist()
                )
                _until(
                    lambda: (
                        publisher.publish(message),
                        np.allclose(devices.positions["left_hand"], wanted),
                    )[1]
                )
                body.route(None)
                body.stop()
            with connect(daemon.endpoint, robot_id="hosted_lab") as successor:
                successor.reset(Scene("s", "hold"))
    finally:
        devices.close()


def test_worker_stop_failure_is_reported_on_daemon_shutdown(tmp_path):
    prefix = f"/failed_stop_{uuid.uuid4().hex[:8]}"
    topics = _topics(prefix)
    devices = FakeDevices(
        topics, {"left_hand": wuji("left"), "right_hand": wuji("right")}
    )
    daemon = RobotDaemon(
        {
            "lab": RobotInstance(
                "franka_wuji",
                overrides=dict(
                    robot_id="lab", control_hz=20.0, startup_timeout_s=6.0, **topics
                ),
            )
        },
        endpoint=f"unix://{tmp_path}/robotd.sock",
    ).start()
    client = connect(daemon.endpoint, robot_id="lab")
    try:
        client.reset(Scene("s", "hold"))
        devices.reject = True
        with pytest.raises(RuntimeError, match="stop is unconfirmed"):
            daemon.close()
        assert not daemon._workers["lab"].process.is_alive()
    finally:
        client.close()
        daemon.close()
        devices.close()

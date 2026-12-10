from types import SimpleNamespace

import pytest

from builtin_interfaces.msg import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from lia_sim.robots.franka_lsharpa_rg20.assets import load_model
from lia_sim.robots.franka_lsharpa_rg20.bridge import DeviceBridge
from lia_sim.robots import load_robot_model, load_device_protocol, robot_module


def test_device_commands_do_not_echo_state_and_native_feedback_keeps_source_time():
    published, warnings = {}, []

    class Node:
        def create_publisher(self, kind, topic, depth):
            messages = published.setdefault(topic, [])
            return SimpleNamespace(publish=messages.append)

        def create_subscription(self, *args):
            return object()

        def get_logger(self):
            return SimpleNamespace(warning=warnings.append, error=warnings.append)

    model = load_model()
    config = robot_module("franka_lsharpa_rg20").config(robot_id="test")
    bridge = DeviceBridge(Node(), model, config)
    measured = {item["name"]: item["initial"] for item in model["joints"]}
    names = list(reversed(measured))
    state = JointState(
        header=Header(stamp=Time(sec=1)),
        name=names,
        position=[measured[name] for name in names],
        velocity=[i * 0.01 for i in range(len(names))],
    )
    bridge._state(state)
    arm = published[config.left_arm.state_topic][-1]
    assert list(arm.velocity) == [names.index(name) * 0.01 for name in arm.name]
    hand_state = published[config.left_hand.state_topic]
    assert len(hand_state) == 1
    command_names = bridge.protocol.hand_names["left_hand"]
    command_values = [measured[name] for name in command_names]
    index = command_names.index("left_index_MCP_FE")
    command_values[index] = 0.2
    bridge._command(
        "left_hand", JointState(name=list(command_names), position=command_values)
    )
    assert len(hand_state) == 1
    assert (
        published["/left_hand_controller/joint_trajectory"][-1]
        .points[0]
        .positions[index]
        == 0.2
    )
    # Physics has moved only partway: state must preserve that measured value.
    measured["left_index_MCP_FE"] = 0.07
    bridge._state(
        JointState(
            header=Header(stamp=Time(sec=2)),
            name=names,
            position=[measured[name] for name in names],
        )
    )
    assert hand_state[-1].position[index] == 0.07
    assert hand_state[-1].header.stamp.sec == 2
    assert not published[config.left_arm.state_topic][-1].velocity
    bridge._state(
        JointState(
            header=Header(stamp=Time(sec=3)),
            name=names,
            position=[measured[name] for name in names],
            velocity=[float("nan")] * len(names),
        )
    )
    assert bridge.last_source_ns == 2 * 10**9
    bridge._command("left_hand", JointState(name=["unknown"], position=[99.0]))
    assert len(published["/left_hand_controller/joint_trajectory"]) == 1
    assert warnings


@pytest.mark.parametrize("name", ["franka_sharpa", "franka_wuji"])
def test_new_variants_publish_both_hands_only_from_native_feedback(name):
    from lia_sim.robots.dual_franka.bridge import DeviceBridge

    published, errors = {}, []

    class Node:
        def create_publisher(self, kind, topic, depth):
            return SimpleNamespace(publish=published.setdefault(topic, []).append)

        def create_subscription(self, *args):
            return object()

        def get_logger(self):
            return SimpleNamespace(warning=errors.append, error=errors.append)

    model = load_robot_model(name)
    config = robot_module(name).config(robot_id="test")
    bridge = DeviceBridge(
        Node(), model, config, protocol=load_device_protocol(name, model)
    )
    names = [item["name"] for item in model["joints"]]
    measured = {name: 0.0 for name in names}
    measured.update({item["name"]: item["initial"] for item in model["joints"]})

    def sample(seconds):
        bridge._state(
            JointState(
                header=Header(stamp=Time(sec=seconds)),
                name=names[::-1],
                position=[measured[name] for name in names[::-1]],
            )
        )

    sample(2)
    for group, topic in (
        ("left_hand", config.left_hand.state_topic),
        ("right_hand", config.right_hand.state_topic),
    ):
        codec = bridge.protocol.hand_codecs[group]
        target = [0.15] * len(codec.wire)
        bridge._command(group, JointState(name=list(codec.wire), position=target))
        assert len(published[topic]) == 1
        packet = published[f"/{group}_controller/joint_trajectory"][-1]
        assert tuple(packet.joint_names) == codec.joints
        assert list(packet.points[0].positions) == target
        for joint in codec.joints:
            measured[joint] = 0.07
    sample(3)
    for topic in (config.left_hand.state_topic, config.right_hand.state_topic):
        assert list(published[topic][-1].position) == [0.07] * len(
            published[topic][-1].name
        )
        assert published[topic][-1].header.stamp.sec == 3
        assert len(published[topic]) == 2
    sample(1)  # Older feedback cannot replace a current sample.
    assert bridge.last_source_ns == 3 * 10**9
    bridge.reset()
    sample(1)
    assert bridge.last_source_ns == 10**9
    assert not errors

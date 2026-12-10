import time
import uuid
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("inspect_robots")

from control_msgs.action import FollowJointTrajectory  # noqa: E402
from inspect_robots.conformance import assert_embodiment_conformant  # noqa: E402
from inspect_robots.errors import EmbodimentFault, SafetyAbort  # noqa: E402
from inspect_robots.scene import Scene  # noqa: E402
from inspect_robots.types import Action  # noqa: E402
from rclpy.action import ActionServer, GoalResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from sensor_msgs.msg import Image, JointState  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from lia_robots.core.lock import DeviceLockedError  # noqa: E402
from lia_robots.core.ros import Ros, image_message  # noqa: E402
from lia_robots.robots.devices import G20Slots, fr3v2, sharpa, wuji  # noqa: E402
from lia_robots.robots.franka_lsharpa_rg20 import franka_lsharpa_rg20  # noqa: E402
from lia_robots.robots.franka_sharpa import franka_sharpa  # noqa: E402
from lia_robots.robots.franka_wuji import franka_wuji  # noqa: E402

SCENE = Scene(id="s", instruction="pick")
DATA = Path(__file__).resolve().parents[2] / "data" / "robots"


def _topics(prefix, *, info=False):
    return dict(
        left_arm={
            "state_topic": f"{prefix}/left/state",
            "action": f"{prefix}/left/jtc",
        },
        right_arm={
            "state_topic": f"{prefix}/right/state",
            "action": f"{prefix}/right/jtc",
        },
        left_hand={
            "state_topic": f"{prefix}/lh/state",
            "command_topic": f"{prefix}/lh/command",
        },
        right_hand={
            "state_topic": f"{prefix}/rh/state",
            "command_topic": f"{prefix}/rh/command",
            **({"info_topic": f"{prefix}/rh/info"} if info else {}),
        },
    )


class FakeDevices:
    """Drivers on the wire: JTC action servers for arms, JointState topics for hands, plus a camera and G20 info."""

    def __init__(self, topics, hands, *, camera=None):
        self.ros = Ros(f"fake_{uuid.uuid4().hex[:8]}")
        node, callbacks = self.ros.node, ReentrantCallbackGroup()
        self.codecs = {"left_arm": fr3v2("left"), "right_arm": fr3v2("right"), **hands}
        home = np.array([0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0])
        self.positions = {
            name: home.copy()
            if name.endswith("arm")
            else (codec.lower + codec.upper) / 2
            for name, codec in self.codecs.items()
        }
        self.measurement_bias = {}
        self.goals = {"left_arm": [], "right_arm": []}
        self.commands = {"left_hand": [], "right_hand": []}
        self.publishing, self.accept_delay_s, self.reject, self.g20_fault = (
            True,
            0.0,
            False,
            False,
        )
        self.state = {
            name: node.create_publisher(JointState, topics[name]["state_topic"], 10)
            for name in self.codecs
        }
        self.servers = [
            ActionServer(
                node,
                FollowJointTrajectory,
                topics[name]["action"],
                lambda handle, name=name: self._execute(name, handle),
                goal_callback=self._accept,
                callback_group=callbacks,
            )
            for name in self.goals
        ]
        for name in self.commands:
            node.create_subscription(
                JointState,
                topics[name]["command_topic"],
                lambda message, name=name: self._hand(name, message),
                10,
                callback_group=callbacks,
            )
        info = topics["right_hand"].get("info_topic")
        self.info = node.create_publisher(String, info, 10) if info else None
        self.camera = (
            (node.create_publisher(Image, camera[0], 10), camera[1]) if camera else None
        )
        node.create_timer(0.02, self._publish, callback_group=callbacks)

    def target(self):
        return np.concatenate(
            [
                self.positions[name]
                for name in ("left_arm", "right_arm", "left_hand", "right_hand")
            ]
        )

    def _accept(self, _request):
        time.sleep(self.accept_delay_s)
        return GoalResponse.REJECT if self.reject else GoalResponse.ACCEPT

    def _execute(self, name, handle):
        target = dict(
            zip(
                handle.request.trajectory.joint_names,
                handle.request.trajectory.points[-1].positions,
            )
        )
        self.goals[name].append(target)
        self.positions[name] = np.array(
            [target[joint] for joint in self.codecs[name].joints]
        )
        handle.succeed()
        return FollowJointTrajectory.Result()

    def _hand(self, name, message):
        self.commands[name].append(message)
        self.positions[name] = self.codecs[name].decode(message)

    def _publish(self):
        stamp = self.ros.node.get_clock().now().to_msg()
        if self.publishing:
            for name, codec in self.codecs.items():
                self.state[name].publish(
                    codec.encode(
                        self.positions[name] + self.measurement_bias.get(name, 0), stamp
                    )
                )
        if self.info is not None:
            self.info.publish(
                String(data='{"hand_joint": "G20", "fault": [%d]}' % self.g20_fault)
            )
        if self.camera is not None:
            publisher, image = self.camera
            publisher.publish(
                image_message(
                    image,
                    encoding="bgr8",
                    stamp_ns=self.ros.clock.now_ns(),
                    frame="cam0",
                )
            )

    def close(self):
        self.ros.close()


def _until(predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def _faulted(embodiment, devices):
    try:
        embodiment.step(Action(data=devices.target()))
    except EmbodimentFault:
        return True
    return False


@pytest.fixture
def rg20():
    prefix = f"/t{uuid.uuid4().hex[:8]}"
    image = np.zeros((4, 6, 3), np.uint8)
    image[..., 0] = 200
    topics = _topics(prefix, info=True)
    embodiment = franka_lsharpa_rg20(
        robot_id="test",
        control_hz=20.0,
        startup_timeout_s=5.0,
        device_ids={"left_arm": f"{prefix}-left"},
        cameras={"cam0": {"topic": f"{prefix}/cam0", "height": 4, "width": 6}},
        command_inputs={
            "teleop": {
                "address": f"{prefix}/teleop",
                "message_type": "sensor_msgs/msg/JointState",
            }
        },
        **topics,
    )
    devices = FakeDevices(
        topics,
        {"left_hand": sharpa("left"), "right_hand": G20Slots("right")},
        camera=(f"{prefix}/cam0", image),
    )
    yield embodiment, devices, prefix
    embodiment.close()
    devices.close()


@pytest.mark.parametrize(
    "factory,dims", [(franka_wuji, 54), (franka_sharpa, 58), (franka_lsharpa_rg20, 52)]
)
def test_declarations_conform(factory, dims):
    embodiment = factory(robot_id="test")
    assert_embodiment_conformant(embodiment.info)
    labels = embodiment.info.action_space.semantics.dim_labels
    assert embodiment.info.action_space.shape == (dims,)
    assert [chain.joints for chain in embodiment.model.chains] == [
        labels[:7],
        labels[7:14],
    ]


def test_model_references_named_meshes():
    urdf = franka_lsharpa_rg20(robot_id="test").model.urdf
    assert (
        "../meshes/fr3v2/link0.dae" in urdf
        and "../meshes/g20/right/thumb_distal.stl" in urdf
    )


def test_reset_observes_state_and_converts_camera(rg20):
    embodiment, devices, _ = rg20
    observation = embodiment.reset(SCENE)
    assert observation.extra["clock_id"] == embodiment.clock.id
    np.testing.assert_allclose(observation.state["joint_pos"], devices.target())
    assert (
        observation.images["cam0"].shape == (4, 6, 3)
        and observation.images["cam0"][0, 0, 2] == 200
    )
    assert observation.instruction == "pick" and embodiment.clock.id == "ros"


def test_get_observation_reads_without_commands_or_control_pacing(rg20, monkeypatch):
    embodiment, devices, _ = rg20
    with pytest.raises(RuntimeError, match="reset"):
        embodiment.get_observation()
    embodiment.reset(SCENE)

    def forbidden(*args, **kwargs):
        pytest.fail("reading observations must not command or pace")

    monkeypatch.setattr(embodiment._pacer, "wait", forbidden)
    for group in embodiment._groups:
        monkeypatch.setattr(group, "command", forbidden)
    first = embodiment.get_observation()
    second = embodiment.get_observation()
    assert first.instruction == SCENE.instruction
    assert first.extra["clock_id"] == embodiment.clock.id
    assert first.image_times["cam0"] > 0
    assert first.extra["sensors"]["cam0"]["sample_id"]
    np.testing.assert_allclose(first.state["joint_pos"], devices.target())
    first.state["joint_pos"][:] = 99
    first.images["cam0"][:] = 99
    np.testing.assert_allclose(second.state["joint_pos"], devices.target())
    assert second.images["cam0"][0, 0, 2] == 200
    embodiment.close()
    with pytest.raises(RuntimeError, match="reset"):
        embodiment.get_observation()


def test_get_observation_applies_existing_stale_state_fault(rg20, monkeypatch):
    embodiment, _, _ = rg20
    embodiment.reset(SCENE)
    now = embodiment.clock.now_ns()
    monkeypatch.setattr(embodiment.clock, "now_ns", lambda: now + 10_000_000_000)
    with pytest.raises(EmbodimentFault, match="state is"):
        embodiment.get_observation()
    assert embodiment._fault is not None


def test_get_observation_runs_while_ros_step_waits(rg20, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    embodiment, devices, _ = rg20
    embodiment.reset(SCENE)
    entered, release = threading.Event(), threading.Event()

    def wait():
        entered.set()
        assert release.wait(3)

    monkeypatch.setattr(embodiment._pacer, "wait", wait)
    with ThreadPoolExecutor(2) as pool:
        step = pool.submit(embodiment.step, Action(devices.target()))
        assert entered.wait(1)
        try:
            observation = pool.submit(embodiment.get_observation).result(0.5)
            assert observation.images["cam0"].shape == (4, 6, 3)
            assert not step.done()
            embodiment.stop()
        finally:
            release.set()
        step.result(2)


def test_step_dispatches_every_group_on_its_wire(rg20):
    embodiment, devices, _ = rg20
    embodiment.reset(SCENE)
    target = devices.target()
    target[0] += 0.02
    target[14] = 0.5
    target[-1] = 100.4
    embodiment.step(Action(data=target))
    _until(lambda: devices.goals["left_arm"] and devices.commands["right_hand"])
    assert devices.goals["left_arm"][-1]["left_fr3v2_joint1"] == pytest.approx(
        target[0]
    )
    assert devices.commands["right_hand"][-1].name[-1] == "Pinky Finger Tip"
    assert devices.commands["right_hand"][-1].position[-1] == 100.0
    assert devices.commands["left_hand"][-1].name[0] == "thumb_CMC_FE"


def test_step_does_not_wait_for_goal_acceptance(rg20):
    embodiment, devices, _ = rg20
    embodiment.reset(SCENE)
    devices.accept_delay_s = 1.0
    started = time.monotonic()
    for _ in range(3):
        embodiment.step(Action(data=devices.target()))
    assert time.monotonic() - started < 0.4


def test_command_hold_timeout_is_independent_of_reads_and_requires_explicit_stop(rg20):
    embodiment, devices, _ = rg20
    embodiment._hold_timeout_s = 0.15
    embodiment.reset(SCENE)
    embodiment.step(Action(data=devices.target()))
    deadline = time.monotonic() + 2
    while True:
        try:
            embodiment.get_observation()
        except EmbodimentFault as error:
            assert "command hold timeout" in str(error)
            break
        assert time.monotonic() < deadline
        time.sleep(0.01)
    with pytest.raises(EmbodimentFault, match="command hold timeout"):
        embodiment.step(Action(data=devices.target()))
    embodiment.stop()
    embodiment.step(Action(data=devices.target()))


def test_rejected_goal_latches_until_a_confirmed_stop(rg20):
    embodiment, devices, _ = rg20
    embodiment.reset(SCENE)
    devices.reject = True
    _until(lambda: _faulted(embodiment, devices))
    with pytest.raises(EmbodimentFault, match="rejected"):
        embodiment.step(Action(data=devices.target()))
    devices.reject = False
    embodiment.stop()
    embodiment.step(Action(data=devices.target()))


def test_stop_without_fresh_state_latches(rg20):
    embodiment, devices, _ = rg20
    embodiment.reset(SCENE)
    devices.publishing = False
    with pytest.raises(EmbodimentFault, match="stop unconfirmed"):
        embodiment.stop()
    with pytest.raises(EmbodimentFault):
        embodiment.step(Action(data=devices.target()))
    devices.publishing = True
    embodiment.stop()


def test_g20_fault_latches(rg20):
    embodiment, devices, _ = rg20
    embodiment.reset(SCENE)
    devices.g20_fault = True
    _until(lambda: _faulted(embodiment, devices))
    with pytest.raises(EmbodimentFault, match="G20"):
        embodiment.step(Action(data=devices.target()))


def test_route_relays_a_command_input(rg20):
    embodiment, devices, prefix = rg20
    embodiment.reset(SCENE)
    embodiment.route("teleop")
    with pytest.raises(SafetyAbort):
        embodiment.step(Action(data=devices.target()))
    hand = sharpa("left")
    teleop = devices.ros.node.create_publisher(JointState, f"{prefix}/teleop", 10)
    wanted = (hand.lower + hand.upper) / 4
    message = JointState(name=list(hand.joints), position=wanted.tolist())
    _until(
        lambda: (
            teleop.publish(message),
            np.allclose(devices.positions["left_hand"], wanted),
        )[1]
    )
    embodiment.route(None)
    embodiment.step(Action(data=devices.target()))


def test_a_device_is_locked_by_one_embodiment(rg20):
    embodiment, _, prefix = rg20
    embodiment.reset(SCENE)
    rival = franka_lsharpa_rg20(
        robot_id="rival", device_ids={"left_arm": f"{prefix}-left"}
    )
    with pytest.raises(DeviceLockedError):
        rival.reset(SCENE)


def test_wuji_speaks_its_driver_names():
    prefix = f"/t{uuid.uuid4().hex[:8]}"
    topics = _topics(prefix)
    embodiment = franka_wuji(
        robot_id="test", control_hz=20.0, startup_timeout_s=5.0, **topics
    )
    devices = FakeDevices(
        topics, {"left_hand": wuji("left"), "right_hand": wuji("right")}
    )
    try:
        embodiment.reset(SCENE)
        embodiment.step(Action(data=devices.target()))
        _until(lambda: devices.commands["left_hand"])
        assert devices.commands["left_hand"][-1].name[0] == "left_finger1_joint1"
    finally:
        embodiment.close()
        devices.close()


def test_g20_needs_its_info_topic():
    with pytest.raises(ValueError, match="info_topic"):
        franka_lsharpa_rg20(robot_id="test", right_hand={"info_topic": ""})


@pytest.mark.parametrize(
    "factory,instance",
    [
        (franka_wuji, "franka_wuji.real.yaml"),
        (franka_wuji, "franka_wuji.isaac.yaml"),
        (franka_wuji, "franka_wuji.example.yaml"),
        (franka_sharpa, "franka_sharpa.isaac.yaml"),
        (franka_sharpa, "franka_sharpa.example.yaml"),
        (franka_lsharpa_rg20, "franka_lsharpa_rg20.real.yaml"),
        (franka_lsharpa_rg20, "franka_lsharpa_rg20.isaac.yaml"),
        (franka_lsharpa_rg20, "franka_lsharpa_rg20.example.yaml"),
    ],
)
def test_instance_configs_load(factory, instance, monkeypatch):
    for name, value in (
        ("FRANKA_LEFT_DEVICE_ID", "l"),
        ("FRANKA_RIGHT_DEVICE_ID", "r"),
        ("WUJI_LEFT_SERIAL", "lw"),
        ("WUJI_RIGHT_SERIAL", "rw"),
    ):
        monkeypatch.setenv(name, value)
    embodiment = factory(str(DATA / instance))
    assert embodiment.info.is_simulated == instance.endswith(".isaac.yaml")
    space = embodiment.info.observation_space
    assert set(embodiment.native_streams) == {spec.name for spec in space.cameras} | {
        field.key for field in space.state.fields if field.key != "joint_pos"
    }


def test_g20_counts_and_urdf_angles_agree_with_the_sdk():
    import xml.etree.ElementTree as ET

    hand = G20Slots("right")
    urdf = ET.fromstring(franka_lsharpa_rg20(robot_id="test").model.urdf)
    limits = {joint.get("name"): joint.find("limit") for joint in urdf.iter("joint")}
    lower = np.array([float(limits[name].get("lower")) for name in hand.model_joints])
    upper = np.array([float(limits[name].get("upper")) for name in hand.model_joints])
    counts = np.linspace(0, 255, 16)
    angles = hand.to_angles(counts, lower, upper)
    assert np.all((lower - 1e-12 <= angles) & (angles <= upper + 1e-12))
    assert angles[0] == pytest.approx(upper[0]) and hand.to_angles(
        [0] * 16, lower, upper
    )[6] == pytest.approx(lower[6])
    np.testing.assert_allclose(hand.to_counts(angles, lower, upper), counts)


def test_a_config_file_names_its_robot_type(tmp_path):
    path = tmp_path / "wrong.yaml"
    path.write_text("robot_type: franka_wuji\nrobot_id: x\n")
    with pytest.raises(ValueError, match="configures franka_wuji, not franka_sharpa"):
        franka_sharpa(str(path))


class Episodes:
    capabilities = frozenset({"seedable", "auto_reset"})

    def __init__(self, devices):
        self.devices, self.seeds = devices, []

    def __call__(self, embodiment, scene, seed):
        self.seeds.append(seed)
        self.devices.positions["left_hand"] = self.devices.codecs[
            "left_hand"
        ].lower.copy()


def test_episode_setup_gets_the_seed_and_reset_waits_for_fresh_state():
    prefix = f"/t{uuid.uuid4().hex[:8]}"
    topics = _topics(prefix)
    devices = FakeDevices(
        topics, {"left_hand": sharpa("left"), "right_hand": sharpa("right")}
    )
    episodes = Episodes(devices)
    embodiment = franka_sharpa(
        robot_id="test",
        control_hz=20.0,
        startup_timeout_s=5.0,
        setup=episodes,
        **topics,
    )
    try:
        assert {"seedable", "auto_reset", "self_paced"} <= embodiment.info.capabilities
        observation = embodiment.reset(SCENE, seed=7)
        assert episodes.seeds == [7]
        np.testing.assert_allclose(
            observation.state["joint_pos"][14:36], sharpa("left").lower
        )
    finally:
        embodiment.close()
        devices.close()


@pytest.mark.parametrize("factory", [franka_wuji, franka_sharpa, franka_lsharpa_rg20])
def test_model_state_conversion_survives_rpc_and_preserves_measurements(factory):
    import xml.etree.ElementTree as ET
    from lia_robots.rpc.codec import pack, unpack

    body = factory(robot_id="state-test")
    labels = body.info.action_space.semantics.dim_labels
    measured = (body.info.action_space.low + body.info.action_space.high) / 2
    public = dict(zip(labels, measured))
    model = unpack(pack(body.model))
    state = model.state(public)
    root = ET.fromstring(model.urdf)
    independent = {
        j.get("name")
        for j in root.findall("joint")
        if j.get("type") != "fixed" and j.find("mimic") is None
    }
    assert set(state) == independent
    assert public == dict(zip(labels, measured))
    assert len(model.chains) == 2 and all(len(c.joints) == 7 for c in model.chains)
    if factory is franka_lsharpa_rg20:
        codec = G20Slots("right")
        limits = {j.get("name"): j.find("limit") for j in root.findall("joint")}
        lower, upper = np.array(
            [
                (float(limits[n].get("lower")), float(limits[n].get("upper")))
                for n in codec.model_joints
            ]
        ).T
        expected = codec.to_angles([public[n] for n in codec.joints], lower, upper)
        np.testing.assert_allclose([state[n] for n in codec.model_joints], expected)
        public["left_thumb_IP"] = -2.75e-10
        assert model.state(public)["left_thumb_IP"] == -2.75e-10
    with pytest.raises(ValueError):
        model.state({})
    with pytest.raises(ValueError):
        model.state({**public, labels[0]: np.nan})


def test_action_guardrail_uses_device_tolerance_without_changing_input():
    from inspect_robots.errors import SafetyAbort

    body = franka_sharpa(
        robot_id="guardrail-test", left_hand={"hold_tolerance": {"left_thumb_IP": 1e-6}}
    )
    space = body.info.action_space
    target = (space.low + space.high) / 2
    index = space.semantics.dim_labels.index("left_thumb_IP")
    target[index] = -2.75e-10
    action = Action(target)
    contribution = body.contribute_guardrails(space)
    approver = contribution.approvers[0][1]
    reviewed = approver.review(action, {})
    assert target[index] == -2.75e-10
    assert reviewed.data[index] == 0.0
    assert reviewed.meta["clamped"] is True
    assert reviewed.meta["limit_adjustments"][0]["joint"] == "left_thumb_IP"
    assert approver.review(reviewed, {}) is reviewed
    target[index] = -0.001
    with pytest.raises(SafetyAbort):
        approver.review(action, {})
    target[index] = 0.0
    target[0] = space.low[0] - 1e-10
    with pytest.raises(SafetyAbort):
        approver.review(action, {})


def test_hold_bounds_are_independent_of_planning_and_observation():
    prefix = "/hold_" + uuid.uuid4().hex[:8]
    topics = _topics(prefix)
    topics["left_arm"]["hold_tolerance"] = {"left_fr3v2_joint1": 0.001}
    topics["left_hand"]["hold_tolerance"] = {"left_thumb_IP": 1e-6}
    body = franka_sharpa(
        robot_id="hold-test", control_hz=20.0, startup_timeout_s=5.0, **topics
    )
    devices = FakeDevices(
        topics, {"left_hand": sharpa("left"), "right_hand": sharpa("right")}
    )
    devices.positions["left_arm"][0] = fr3v2("left").upper[0]
    devices.positions["left_hand"][4] = 0.0
    devices.measurement_bias = {
        "left_arm": np.array([0.0005, 0, 0, 0, 0, 0, 0]),
        "left_hand": np.array([0, 0, 0, 0, -2.75e-10] + [0] * 17),
    }
    try:
        obs = body.reset(SCENE)
        assert obs.state["joint_pos"][0] > body.info.action_space.high[0]
        assert obs.state["joint_pos"][18] < 0
        body.stop()
        assert (
            devices.goals["left_arm"][-1]["left_fr3v2_joint1"] == fr3v2("left").upper[0]
        )
        assert devices.commands["left_hand"][-1].position[4] == 0.0
        with pytest.raises(ValueError):
            body.step(Action(obs.state["joint_pos"]))
        for group in (body._groups[0], body._groups[2]):
            with pytest.raises(ValueError, match="outside bounds"):
                group.command(group.state()[0], 0.1)
        good = devices.target()
        body.step(Action(good))
    finally:
        body.close()
        devices.close()


def test_stop_still_holds_other_groups_when_one_measurement_is_out_of_bounds():
    prefix = "/hold_fail_" + uuid.uuid4().hex[:8]
    topics = _topics(prefix)
    body = franka_sharpa(
        robot_id="hold-fail", control_hz=20.0, startup_timeout_s=5.0, **topics
    )
    devices = FakeDevices(
        topics, {"left_hand": sharpa("left"), "right_hand": sharpa("right")}
    )
    try:
        body.reset(SCENE)
        devices.positions["left_arm"][0] = fr3v2("left").upper[0] + 0.1
        _until(lambda: body._groups[0].state()[0][0] > fr3v2("left").upper[0])
        counts = (
            len(devices.goals["right_arm"]),
            len(devices.commands["left_hand"]),
            len(devices.commands["right_hand"]),
        )
        with pytest.raises(EmbodimentFault, match="left_fr3v2_joint1"):
            body.stop()
        _until(
            lambda: all(
                a > b
                for a, b in zip(
                    (
                        len(devices.goals["right_arm"]),
                        len(devices.commands["left_hand"]),
                        len(devices.commands["right_hand"]),
                    ),
                    counts,
                )
            )
        )
        with pytest.raises(EmbodimentFault):
            body.step(
                Action(
                    np.clip(
                        devices.target(),
                        body.info.action_space.low,
                        body.info.action_space.high,
                    )
                )
            )
        devices.positions["left_arm"][0] = 0.0
        _until(lambda: body._groups[0].state()[0][0] == 0.0)
        body.stop()
        body.step(Action(devices.target()))
    finally:
        body.close()
        devices.close()

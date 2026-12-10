import threading
import time

import numpy as np
import pytest

pytest.importorskip("inspect_robots")

from inspect_robots.conformance import assert_embodiment_conformant  # noqa: E402
from inspect_robots.embodiment import Embodiment as InspectEmbodiment  # noqa: E402
from inspect_robots.errors import EmbodimentFault, SafetyAbort  # noqa: E402
from inspect_robots.scene import Scene  # noqa: E402
from inspect_robots.types import Action  # noqa: E402

from lia_robots.core.embodiment import NativeStream  # noqa: E402
from lia_robots.robots.mock import MockEmbodiment  # noqa: E402

SCENE = Scene(id="s", instruction="move")
TELEOP = NativeStream(
    "ros2", "/mock/teleop/joint_command", "sensor_msgs/msg/JointState"
)


def _mock(**kwargs):
    mock = MockEmbodiment(command_inputs={"teleop": TELEOP}, **kwargs)
    mock.reset(SCENE)
    return mock


def _positions(mock):
    return mock.get_observation().state["joint_pos"]


def test_declarations_conform_to_inspect_and_lia():
    mock = MockEmbodiment()
    assert_embodiment_conformant(mock.info)
    assert isinstance(mock, InspectEmbodiment)
    assert mock.model.chains[0].joints == mock.info.action_space.semantics.dim_labels
    assert dict(mock.native_streams) == {}


def test_step_paces_and_moves_at_bounded_speed():
    mock = _mock(control_hz=20.0, max_velocity=1.0)
    started = time.monotonic()
    for _ in range(4):
        result = mock.step(Action(data=np.array([2.0, -2.0])))
    elapsed = time.monotonic() - started
    shoulder, elbow = result.observation.state["joint_pos"]
    assert 0.18 <= elapsed < 0.3
    assert 0.15 <= shoulder <= elapsed + 0.01 and elbow == pytest.approx(-shoulder)


def test_silence_holds_position():
    mock = _mock(control_hz=20.0, hold_timeout_s=0.1)
    mock.step(Action(data=np.array([2.0, 0.0])))
    time.sleep(0.2)
    held = _positions(mock)
    time.sleep(0.1)
    np.testing.assert_array_equal(_positions(mock), held)
    assert held[0] < 0.2


def test_stop_preempts_a_step_and_holds():
    mock = _mock(control_hz=2.0, hold_timeout_s=1.0)
    stepping = threading.Thread(
        target=mock.step, args=(Action(data=np.array([2.0, 0.0])),)
    )
    stepping.start()
    time.sleep(0.1)
    mock.stop()
    held = _positions(mock)
    stepping.join()
    np.testing.assert_array_equal(_positions(mock), held)
    assert 0 < held[0] < 0.2


def test_unconfirmed_stop_latches_fault_until_a_confirmed_stop():
    mock = _mock()
    mock.stops_confirm = False
    with pytest.raises(EmbodimentFault):
        mock.stop()
    with pytest.raises(EmbodimentFault):
        mock.step(Action(data=np.zeros(2)))
    with pytest.raises(EmbodimentFault):
        mock.route("teleop")
    with pytest.raises(EmbodimentFault):
        mock.reset(SCENE)
    mock.stops_confirm = True
    mock.stop()
    mock.step(Action(data=np.zeros(2)))


def test_device_fault_latches_like_an_unconfirmed_stop():
    mock = _mock()
    mock.inject_fault("elbow encoder lost")
    with pytest.raises(EmbodimentFault, match="encoder"):
        mock.step(Action(data=np.zeros(2)))
    mock.stop()
    mock.step(Action(data=np.zeros(2)))


def test_route_hands_control_to_an_input_and_back():
    mock = _mock()
    with pytest.raises(ValueError):
        mock.route("joystick")
    mock.route("teleop")
    with pytest.raises(SafetyAbort):
        mock.step(Action(data=np.zeros(2)))
    mock.route(None)
    mock.step(Action(data=np.zeros(2)))
    mock.route("teleop")
    mock.stop()
    mock.step(Action(data=np.zeros(2)))


@pytest.mark.parametrize(
    "data", [np.array([3.0, 0.0]), np.array([np.nan, 0.0]), np.zeros(3)]
)
def test_invalid_actions_are_rejected_without_moving(data):
    mock = _mock()
    with pytest.raises(ValueError):
        mock.step(Action(data=data))
    np.testing.assert_array_equal(_positions(mock), np.zeros(2))


def test_hold_timeout_must_exceed_a_control_period():
    with pytest.raises(ValueError):
        MockEmbodiment(control_hz=10.0, hold_timeout_s=0.1)


def test_get_observation_requires_reset_and_preserves_instruction():
    mock = MockEmbodiment()
    with pytest.raises(RuntimeError, match="reset"):
        mock.get_observation()
    initial = mock.reset(SCENE)
    current = mock.get_observation()
    assert current.instruction == initial.instruction == SCENE.instruction
    current.state["joint_pos"][:] = 99
    np.testing.assert_array_equal(
        mock.get_observation().state["joint_pos"], np.zeros(2)
    )
    mock.close()
    with pytest.raises(RuntimeError, match="reset"):
        mock.get_observation()


def test_reads_do_not_renew_hold_deadline_or_advance_control_pacer(monkeypatch):
    mock = _mock(hold_timeout_s=0.1)
    now = [mock.clock.now_ns()]
    monkeypatch.setattr(mock.clock, "now_ns", lambda: now[0])
    monkeypatch.setattr(mock._pacer, "wait", lambda: None)
    mock.step(Action(np.array([2.0, 0.0])))
    deadline = mock._hold_at_ns
    monkeypatch.setattr(mock._pacer, "wait", lambda: pytest.fail("read must not pace"))
    for i in range(1, 31):
        now[0] += 10_000_000
        obs = mock.get_observation()
        assert obs.state["joint_pos"][0] == pytest.approx(min(i * 0.01, 0.1))
    assert mock._hold_at_ns == deadline
    mock.route("teleop")
    assert mock.get_observation().state["joint_pos"][0] == pytest.approx(0.1)
    mock.inject_fault("encoder lost")
    with pytest.raises(EmbodimentFault, match="encoder"):
        mock.get_observation()

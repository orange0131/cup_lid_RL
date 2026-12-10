from types import SimpleNamespace as NS

import numpy as np
import pytest

from lia_policies.pi05_single_franka.protocol import JOINT_NAMES, SingleFrankaConfig
from lia_workbench.experiments import expo_gello as module


def test_native_execution_waits_for_realtime_ack_and_logs_joint_targets(monkeypatch):
    clock = NS(now=10.0)
    monkeypatch.setattr(module.time, "monotonic", lambda: clock.now)
    sent, logs = [], []
    body = NS(
        get_observation=lambda: NS(state={"joint_pos": np.zeros(7)}),
        submit_joint_target=lambda target, **kw: sent.append((target.copy(), kw)),
        joint_target_applied=lambda: False,
    )
    policy = module._NoPolicy(SingleFrankaConfig(checkpoint_ref="unused"))
    execution = module._GelloExecution(body, policy, logs.append, lambda: False)
    metadata = {"control_source": "human"}
    assert execution.operator_target(np.zeros(7), np.full(7, 0.01), metadata)
    assert not execution.operator_target(np.zeros(7), np.full(7, 0.02), metadata)
    assert len(sent) == 1
    reference, info = execution.reference()
    np.testing.assert_allclose(reference, 0.01)
    assert info["execution_mode"] == "gello_impedance"
    assert not info["target_acknowledged"]
    body.joint_target_applied = lambda: True
    execution.poll()
    assert execution.pending is None
    assert execution.reference()[1]["target_acknowledged"]
    assert [r["event"] for r in logs] == [
        "joint_target_submitted",
        "joint_target_applied",
    ]


def test_native_execution_rejects_missing_ack_and_persistent_tracking_error(
    monkeypatch,
):
    clock = NS(now=10.0)
    monkeypatch.setattr(module.time, "monotonic", lambda: clock.now)
    body = NS(
        get_observation=lambda: NS(state={"joint_pos": np.zeros(7)}),
        submit_joint_target=lambda *args, **kwargs: None,
        joint_target_applied=lambda: False,
    )
    settings = SingleFrankaConfig(checkpoint_ref="unused")
    execution = module._GelloExecution(
        body, module._NoPolicy(settings), lambda _: None, lambda: False
    )
    execution.operator_target(
        np.zeros(7), np.full(7, 0.01), {"control_source": "handoff"}
    )
    clock.now += 0.101
    with pytest.raises(TimeoutError, match="acknowledged"):
        execution.poll()
    execution.check(np.full(7, 1.0), clock.now)
    clock.now += settings.track_hold_s + 0.01
    with pytest.raises(RuntimeError, match="diverged"):
        execution.check(np.full(7, 1.0), clock.now)


def test_native_execution_only_checks_receipts_for_a_pending_command(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(module.time, "monotonic", lambda: 10)
    body = NS(
        get_observation=lambda: NS(state={"joint_pos": np.zeros(29)}),
        joint_target_applied=Mock(
            side_effect=RuntimeError("Sharpa feedback is stale during operator control")
        ),
    )
    execution = module._GelloExecution(
        body,
        module._NoPolicy(SingleFrankaConfig(checkpoint_ref="unused")),
        lambda _: None,
        lambda: False,
    )
    execution.poll()
    body.joint_target_applied.assert_not_called()
    execution.pending = 10
    with pytest.raises(RuntimeError, match="Sharpa feedback is stale"):
        execution.poll()
    body.joint_target_applied.assert_called_once()


def test_bounded_goal_records_controller_reference_and_checks_its_tracking(monkeypatch):
    from unittest.mock import Mock

    clock = NS(now=10.0)
    monkeypatch.setattr(module.time, "monotonic", lambda: clock.now)
    feedback = dict(
        reference_position=[0.02] * 7,
        reference_velocity=[0.3] * 7,
        position=[0.0] * 7,
        velocity=[0.2] * 7,
        state_time_ns=123,
    )
    body = NS(
        teleop_backend="streaming_impedance",
        get_observation=lambda: NS(state={"joint_pos": np.zeros(29)}),
        submit_joint_target=Mock(),
        joint_target_applied=lambda: True,
        joint_target_feedback=lambda: feedback,
    )
    execution = module._GelloExecution(
        body,
        module._NoPolicy(
            module._TeleopSettings(30, tuple(str(i) for i in range(29)), 90)
        ),
        lambda _: None,
        lambda: False,
    )
    target = np.r_[np.ones(7), np.zeros(22)]
    execution.operator_target(
        np.zeros(29),
        target,
        {"control_source": "human", "joint_goal_velocity_limit": 0.72},
    )
    assert body.submit_joint_target.call_args.kwargs == dict(
        hold=False, velocity_limit=0.72
    )
    reference, metadata = execution.reference()
    np.testing.assert_allclose(reference, np.r_[np.full(7, 0.02), np.zeros(22)])
    assert metadata["action_source"] == "controller_joint_reference"
    np.testing.assert_allclose(metadata["submitted_joint_goal"], target)
    assert metadata["arm_controller"]["reference_velocity"] == [0.3] * 7
    execution.check(np.zeros(29), clock.now)
    clock.now += 1
    execution.check(np.zeros(29), clock.now)
    feedback["reference_position"] = [0.3] * 7
    execution.check(np.zeros(29), clock.now)
    clock.now += 0.51
    with pytest.raises(RuntimeError, match="persistently diverged"):
        execution.check(np.zeros(29), clock.now)


def test_streaming_mapper_submits_goal_instead_of_measured_position_step(
    sharpa_station,
):
    body, source, settings, _, commands = sharpa_station
    body.teleop_backend = "streaming_impedance"
    execution = module._GelloExecution(
        body, module._NoPolicy(settings), lambda _: None, lambda: False
    )
    operator = module.Intervention(source, execution, lambda _: None)
    operator.mode = "human"
    operator.robot_anchor = np.zeros(7)
    operator.gello_anchor = np.zeros(7)
    operator.tick(body.get_observation(), (np.full(7, 0.5), 10, [], set()))
    target, source_name = commands[-1]
    assert source_name == "human"
    np.testing.assert_allclose(target[:7], 0.5)
    np.testing.assert_allclose(target[7:], 0.024)
    assert operator.goal_velocity_limit == pytest.approx(0.72)


def test_confirmed_hold_renews_hand_watchdog_without_resubmitting_arm(monkeypatch):
    from unittest.mock import Mock

    clock = NS(now=10.0, last_hand_command=10.0)
    monkeypatch.setattr(module.time, "monotonic", lambda: clock.now)

    def renew():
        assert clock.now - clock.last_hand_command < 0.5
        clock.last_hand_command = clock.now

    body = NS(
        get_observation=lambda: NS(state={"joint_pos": np.zeros(29)}),
        submit_joint_target=Mock(),
        joint_target_applied=Mock(return_value=False),
        renew_joint_target=Mock(side_effect=renew),
    )
    execution = module._GelloExecution(
        body,
        module._NoPolicy(SingleFrankaConfig(checkpoint_ref="unused")),
        lambda _: None,
        lambda: False,
    )
    execution.operator_target(np.zeros(29), np.zeros(29), {"control_source": "handoff"})
    body.renew_joint_target.assert_not_called()
    body.joint_target_applied.return_value = True
    execution.poll()
    for _ in range(60):
        clock.now += 1 / 30
        execution.poll()
    assert body.submit_joint_target.call_count == 1
    assert body.renew_joint_target.call_count == 60
    execution.operator_target(np.zeros(29), np.zeros(29), {"control_source": "human"})
    execution.poll()
    assert body.renew_joint_target.call_count == 60


def test_cancelled_hold_does_not_renew_hand_watchdog():
    from unittest.mock import Mock

    body = NS(
        get_observation=lambda: NS(state={"joint_pos": np.zeros(29)}),
        renew_joint_target=Mock(),
    )
    execution = module._GelloExecution(
        body,
        module._NoPolicy(SingleFrankaConfig(checkpoint_ref="unused")),
        lambda _: None,
        lambda: True,
    )
    execution.metadata = {"control_source": "handoff"}
    with pytest.raises(RuntimeError, match="cancelled"):
        execution.poll()
    body.renew_joint_target.assert_not_called()


@pytest.fixture
def station(monkeypatch):
    clock = NS(now=0.0)
    monkeypatch.setattr(module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        module.time, "sleep", lambda dt: setattr(clock, "now", clock.now + dt)
    )
    events, commands = [], []
    body = NS(
        q=np.zeros(7),
        info=NS(
            control_hz=20,
            action_space=NS(
                low=np.full(7, -3),
                high=np.full(7, 3),
                semantics=NS(dim_labels=JOINT_NAMES, max_step=np.full(7, 0.05)),
            ),
        ),
        reset=lambda scene: events.append("reset"),
        stop=lambda: events.append("stop"),
    )
    body.get_observation = lambda: NS(
        state={"joint_pos": body.q.copy()}, state_time=clock.now
    )

    class Execution:
        def __init__(self, body, policy, log, cancelled, *, enforce_runtime_limit=True):
            self.body, self.policy, self.pending = body, policy, None
            self.scheduler = NS(check=lambda *args: None)

        def poll(self):
            pass

        def operator_target(self, current, target, metadata):
            commands.append((target.copy(), metadata["control_source"]))
            body.q = target.copy()

        def reference(self):
            return body.q.copy(), {}

        def operator_hold_ready(self, target, metadata):
            return True

        def resume_policy(self):
            pytest.fail("C must not enable policy execution")

        def action(self, observation):
            pytest.fail("standalone must never request policy actions")

    monkeypatch.setattr(module, "_GelloExecution", Execution)
    source = NS(
        reset=lambda: events.append("input_reset"),
        config=NS(
            left=NS(
                joint_sensitivity=np.ones(7),
                max_relative_delta=np.ones(7),
                joint_limit_margin=np.zeros(7),
            ),
            max_target_velocity=0.8,
        ),
    )
    return body, source, SingleFrankaConfig(checkpoint_ref="unused"), events, commands


def test_a_click_toggles_release_keeps_control_c_ignored_b_stops(station):
    body, source, settings, events, commands = station
    samples = [
        (0, [], set()),
        (0, [], set()),
        (0, [], set()),
        (0, [("takeover", "pressed")], {"takeover"}),
        (0, [("takeover", "released")], set()),
        (0, [], set()),
        (0.02, [], set()),
        (0.03, [], set()),
        (0.03, [("takeover", "pressed")], {"takeover"}),
        (0.2, [("takeover", "released")], set()),
        (0.2, [], set()),
        (0.5, [("resume", "pressed")], {"resume"}),
        (0.5, [("finish", "pressed")], {"finish"}),
    ]
    iterator = iter(samples)

    def poll():
        q, edges, down = next(iterator)
        return np.full(7, q), module.time.monotonic(), edges, down

    source.poll = poll
    logs = []
    assert module.teleoperate(body, source, settings, 60, logs.append) == "pedal_b"
    assert events == ["input_reset", "reset", "stop"]
    assert commands[0][1] == "handoff"
    assert any(kind == "human" and np.any(q > 0) for q, kind in commands)
    np.testing.assert_allclose(body.q, 0.03)
    confirmed = [
        row["to"] for row in logs if row["event"] == "control_handoff_confirmed"
    ]
    assert confirmed == ["hold", "human", "hold"]


def test_second_a_click_during_handoff_cancels_takeover(station):
    body, source, settings, events, commands = station
    samples = [
        (0, [], set()),
        (0, [], set()),
        (0, [], set()),
        (0, [("takeover", "pressed")], {"takeover"}),
        (0, [("takeover", "released")], set()),
        (0, [("takeover", "pressed")], {"takeover"}),
        (0.02, [("takeover", "released")], set()),
        (0.02, [("finish", "pressed")], {"finish"}),
    ]
    iterator = iter(samples)

    def poll():
        q, edges, down = next(iterator)
        return np.full(7, q), module.time.monotonic(), edges, down

    source.poll = poll
    assert module.teleoperate(body, source, settings, 60, lambda row: None) == "pedal_b"
    assert events[-1] == "stop"
    assert all(kind == "handoff" for _, kind in commands)
    np.testing.assert_array_equal(body.q, 0)


def test_holding_a_does_not_toggle_again(station):
    body, source, settings, events, commands = station
    samples = [
        (0, [], set()),
        (0, [], set()),
        (0, [], set()),
        (0, [("takeover", "pressed")], {"takeover"}),
        (0, [], {"takeover"}),
        (0, [], {"takeover"}),
        (0.02, [], {"takeover"}),
        (0.03, [], {"takeover"}),
        (0.03, [("takeover", "released")], set()),
        (0.03, [("finish", "pressed")], {"finish"}),
    ]
    iterator = iter(samples)

    def poll():
        q, edges, down = next(iterator)
        return np.full(7, q), module.time.monotonic(), edges, down

    source.poll = poll
    assert module.teleoperate(body, source, settings, 60, lambda row: None) == "pedal_b"
    assert any(kind == "human" and np.any(q > 0) for q, kind in commands)
    np.testing.assert_allclose(body.q, 0.03)


@pytest.mark.parametrize("mode", ["hold", "human", "policy"])
def test_multiple_a_clicks_in_one_poll_keep_order_and_b_has_priority(station, mode):
    body, source, settings, events, commands = station
    execution = module._GelloExecution(
        body, module._NoPolicy(settings), lambda _: None, lambda: False
    )
    operator = module.Intervention(source, execution, lambda _: None)
    operator.mode = mode
    edges = [("takeover", "pressed"), ("takeover", "released"), ("takeover", "pressed")]
    operator.observe((np.zeros(7), 0, edges, {"takeover"}))
    assert operator.mode == "acquiring"
    assert operator.desired == ("human" if mode == "human" else "hold")
    operator.observe(
        (
            np.zeros(7),
            0,
            [("takeover", "pressed"), ("finish", "pressed")],
            {"takeover", "finish"},
        )
    )
    assert operator.finish_requested
    assert operator.desired == "ending"
    operator.observe((np.zeros(7), 0, [("takeover", "pressed")], {"takeover"}))
    assert operator.desired == "ending"


@pytest.mark.parametrize("error", [RuntimeError("stale input"), KeyboardInterrupt()])
def test_input_fault_and_interrupt_stop_before_propagating(station, error):
    body, source, settings, events, commands = station

    def poll():
        raise error

    source.poll = poll
    with pytest.raises(type(error)):
        module.teleoperate(body, source, settings, 60, lambda row: None)
    assert events[-1] == "stop"
    assert commands == []


def test_time_limit_stops_without_policy(station):
    body, source, settings, events, commands = station
    source.poll = lambda: (np.zeros(7), module.time.monotonic(), [], set())
    assert (
        module.teleoperate(body, source, settings, 0.5, lambda row: None)
        == "time_limit"
    )
    assert events[-1] == "stop"
    assert all(kind == "handoff" for _, kind in commands)


def test_feedback_loss_while_holding_still_stops(station):
    body, source, settings, events, commands = station
    read = body.get_observation

    def observation():
        if module.time.monotonic() >= 0.3:
            raise RuntimeError("state is 0.301 s old")
        return read()

    body.get_observation = observation
    source.poll = lambda: (np.zeros(7), module.time.monotonic(), [], set())
    with pytest.raises(RuntimeError, match="state is 0.301 s old"):
        module.teleoperate(body, source, settings, 0, lambda _: None)
    assert events[-1] == "stop"
    assert all(kind == "handoff" for _, kind in commands)


def test_unlimited_runs_past_old_limit_until_pedal_b(station):
    body, source, settings, events, commands = station

    def poll():
        finish = module.time.monotonic() > 125
        return (
            np.zeros(7),
            module.time.monotonic(),
            [("finish", "pressed")] if finish else [],
            {"finish"} if finish else set(),
        )

    source.poll = poll
    assert module.teleoperate(body, source, settings, 0, lambda _: None) == "pedal_b"
    assert module.time.monotonic() > 125
    assert events[-1] == "stop"


@pytest.mark.parametrize("enforce_limit", [True, False])
def test_runtime_limit_can_be_disabled_without_disabling_tracking(
    monkeypatch, enforce_limit
):
    monkeypatch.setattr(module.time, "monotonic", lambda: 0)
    body = NS(get_observation=lambda: NS(state={"joint_pos": np.zeros(7)}))
    settings = SingleFrankaConfig(checkpoint_ref="unused")
    execution = module._GelloExecution(
        body,
        module._NoPolicy(settings),
        lambda _: None,
        lambda: False,
        enforce_runtime_limit=enforce_limit,
    )
    now = settings.max_runtime_s + 10
    if enforce_limit:
        with pytest.raises(TimeoutError, match="maximum runtime"):
            execution.check(np.zeros(7), now)
    else:
        execution.check(np.zeros(7), now)
        execution.check(np.ones(7), now)
        with pytest.raises(RuntimeError, match="diverged"):
            execution.check(np.ones(7), now + settings.track_hold_s + 0.01)


@pytest.mark.parametrize("seconds", ["0", "120", "3600"])
def test_cli_accepts_unlimited_and_finite_runtime(monkeypatch, tmp_path, seconds):
    config = tmp_path / "config.json"
    config.write_text('{"policy": {"checkpoint_ref": "unused"}}')
    monkeypatch.setattr(module.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "q")
    module.main(["--config", str(config), "--seconds", seconds])


def test_standalone_main_uses_joint_only_body_with_camera_config(monkeypatch, tmp_path):
    import json
    import lia_robots.teleop.gello as gello
    import lia_workbench

    robot_config = tmp_path / "robot.yaml"
    robot_config.write_text(
        "robot_id: test\n"
        "device_id: test-no-hardware\n"
        "cameras:\n"
        "  cam1:\n"
        "    topic: /unavailable/cam1/color/image_raw\n"
        "    height: 530\n"
        "    width: 848\n"
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "robot_config": str(robot_config),
                "policy": {"checkpoint_ref": "unused"},
            }
        )
    )
    input_config = tmp_path / "gello.json"
    input_config.write_text("{}")
    events, logs = [], []
    source = NS(identity={}, close=lambda: events.append("input_closed"))
    run = NS(log=logs.append, finish=lambda **kw: events.append("run_finished"))
    monkeypatch.setattr(module.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(gello, "GelloInput", lambda _: source)
    monkeypatch.setattr(lia_workbench, "init", lambda **kw: run)

    def teleoperate(body, source, settings, seconds, log):
        assert not body.info.observation_space.cameras
        assert body._ros is None
        assert seconds == 0
        events.append("teleoperate")
        return "pedal_b"

    monkeypatch.setattr(module, "teleoperate", teleoperate)
    module.main(
        [
            "--config",
            str(config),
            "--gello-settings",
            str(input_config),
            "--seconds",
            "0",
        ]
    )
    assert events == ["teleoperate", "input_closed", "run_finished"]
    assert logs[-1] == {"event": "gello_teleop_finished", "reason": "pedal_b"}


@pytest.fixture
def sharpa_station(station):
    from lia_robots.robots.devices import sharpa

    body, source, _, events, commands = station
    names = JOINT_NAMES + sharpa("left").joints
    body.q = np.zeros(29)
    body.info.control_hz = 30
    body.info.action_space = NS(
        low=np.full(29, -3),
        high=np.full(29, 3),
        semantics=NS(dim_labels=names, max_step=np.full(29, 1 / 30)),
    )
    source.hand_sample = lambda: (np.full(22, 0.3), module.time.monotonic())
    settings = module._TeleopSettings(30, names, 120)
    return body, source, settings, events, commands


def test_standalone_sharpa_controls_arm_and_hand_at_thirty_hz(sharpa_station):
    body, source, settings, events, commands = sharpa_station
    samples = iter(
        [
            (0, [], set()),
            (0, [], set()),
            (0, [], set()),
            (0, [("takeover", "pressed")], {"takeover"}),
            (0, [("takeover", "released")], set()),
            (0, [], set()),
            (0.02, [("resume", "pressed")], {"resume"}),
            (0.02, [("takeover", "pressed")], {"takeover"}),
            (0.02, [("finish", "pressed")], {"finish"}),
        ]
    )

    def poll():
        q, edges, down = next(samples)
        return np.full(7, q), module.time.monotonic(), edges, down

    source.poll = poll
    logs = []
    assert module.teleoperate(body, source, settings, 0, logs.append) == "pedal_b"
    human = [target for target, kind in commands if kind == "human"]
    assert human and all(target.shape == (29,) for target in human)
    assert np.max(body.q[:7]) > 0
    assert np.max(body.q[7:]) > 0
    assert max(np.max(abs(q)) for q in np.diff(human, axis=0)) <= 0.8 / 30 * 0.9
    assert events[-1] == "stop"
    times = [r["state_time"] for r in logs if r["event"] == "gello_teleop_sample"]
    np.testing.assert_allclose(np.diff(times), 1 / 30)


def test_standalone_sharpa_glove_loss_stops_both_devices(sharpa_station):
    body, source, settings, events, commands = sharpa_station
    polls = 0

    def poll():
        nonlocal polls
        polls += 1
        edges = [("takeover", "pressed")] if polls == 4 else []
        return np.zeros(7), module.time.monotonic(), edges, set()

    def missing_hand():
        raise RuntimeError("Sharpa glove input is stale")

    source.poll, source.hand_sample = poll, missing_hand
    with pytest.raises(RuntimeError, match="glove input is stale"):
        module.teleoperate(body, source, settings, 0, lambda _: None)
    assert events[-1] == "stop"
    assert all(kind == "handoff" for _, kind in commands)


def test_standalone_sharpa_main_needs_no_checkpoint_or_cameras(monkeypatch, tmp_path):
    import json
    import lia_robots.teleop.gello_sharpa as glove
    import lia_workbench

    robot_config = tmp_path / "robot.yaml"
    robot_config.write_text(
        "robot_id: test\ndevice_id: test-arm\nhand_device_id: test-hand\n"
        "cameras:\n  cam0:\n    topic: /unavailable/image_raw\n"
        "    height: 400\n    width: 640\n"
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "robot_config": str(robot_config),
                "robot_profile": "left_fr3_sharpa_position_v2",
                "policy": {"checkpoint_ref": "/does-not-exist"},
            }
        )
    )
    input_config = tmp_path / "gello.json"
    input_config.write_text("{}")
    events = []
    source = NS(identity={}, close=lambda: events.append("input_closed"))
    run = NS(log=lambda _: None, finish=lambda **kw: events.append("run_finished"))
    monkeypatch.setattr(module.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(glove, "GelloSharpaInput", lambda _: source)
    monkeypatch.setattr(lia_workbench, "init", lambda **kw: run)

    def teleoperate(body, source, settings, seconds, log):
        assert not body.info.observation_space.cameras
        assert body._ros is None
        assert body.info.control_hz == settings.control_hz == 30
        assert body.teleop_backend == "streaming_impedance"
        assert body.arm_backend == "streaming_impedance"
        assert len(body.info.action_space.low) == len(settings.joint_names) == 29
        assert seconds == 0
        events.append("teleoperate")
        return "pedal_b"

    monkeypatch.setattr(module, "teleoperate", teleoperate)
    module.main(
        [
            "--config",
            str(config),
            "--gello-settings",
            str(input_config),
            "--seconds",
            "0",
        ]
    )
    assert events == ["teleoperate", "input_closed", "run_finished"]


@pytest.mark.parametrize("seconds", ["-1", "nan", "inf"])
def test_cli_rejects_invalid_runtime(seconds, capsys):
    with pytest.raises(SystemExit) as error:
        module.main(["--seconds", seconds])
    assert error.value.code == 2
    assert "finite and non-negative" in capsys.readouterr().err


def test_unconfirmed_stop_is_not_reported_success(station):
    body, source, settings, events, commands = station
    source.poll = lambda: (np.zeros(7), 0, [("finish", "pressed")], {"finish"})

    def stop():
        raise RuntimeError("stop unconfirmed")

    body.stop = stop
    with pytest.raises(RuntimeError, match="stop unconfirmed"):
        module.teleoperate(body, source, settings, 60, lambda row: None)

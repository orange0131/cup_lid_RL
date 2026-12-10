import threading

import numpy as np
import pytest

from lia_workbench.agent.config import RobotConfig
from lia_workbench.agent.robots import RobotAdapter
from lia_robots.robots.mock import MockEmbodiment


def test_bounded_motion_checks_measured_feedback_and_cancel():
    adapter = RobotAdapter(MockEmbodiment(), RobotConfig())
    assert adapter.describe()["groups"]["arm"] == ["shoulder", "elbow"]
    adapter.prepare()
    plan = adapter.plan("arm", {"shoulder": 0.08, "elbow": -0.04})
    assert plan["duration_s"] > 0
    result = adapter.execute(plan["plan_id"], threading.Event(), lambda _: None)
    assert result["feedback_reached"] and result["sequence_complete"]
    assert result["task_success"] is None
    assert abs(result["feedback"]["positions"]["shoulder"] - 0.08) <= 0.02
    other = adapter.plan("arm", {"shoulder": 0.0, "elbow": 0.0})
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        adapter.execute(other["plan_id"], cancelled, lambda _: None)
    adapter.stop()
    adapter.close()


def test_stop_reports_fresh_measured_hold_evidence():
    adapter = RobotAdapter(MockEmbodiment(), RobotConfig())
    adapter.prepare()
    result = adapter.stop()
    assert result["stop_confirmed"]
    assert result["stop_evidence"]["sample_count"] >= 2
    assert (
        result["stop_evidence"]["last_source_time"]
        > result["stop_evidence"]["first_source_time"]
    )
    assert result["stop_evidence"]["max_position_change"] <= 0.02
    adapter.close()


def test_measured_hold_normalization_preserves_strict_requested_targets():
    from dataclasses import replace

    body = MockEmbodiment()
    body.hold_tolerances = {"elbow": 0.01}
    adapter = RobotAdapter(body, RobotConfig(groups={"shoulder_only": ["shoulder"]}))
    adapter.prepare()
    observation = body.get_observation
    lower = float(body.info.action_space.low[1])
    body.get_observation = lambda: replace(
        observation(),
        state={
            "joint_pos": np.array([observation().state["joint_pos"][0], lower - 1e-9])
        },
    )
    plan = adapter.plan("shoulder_only", {"shoulder": 0.02}, require_backend=False)
    assert plan["start"]["elbow"] == lower
    assert plan["measured_start"]["elbow"] == lower - 1e-9
    assert plan["start_adjustments"] == [
        {"joint": "elbow", "measured": lower - 1e-9, "corrected": lower}
    ]
    assert body.get_observation().state["joint_pos"][1] == lower - 1e-9
    commands = []
    step = body.step

    def capture(action):
        commands.append(action.data.copy())
        return step(action)

    body.step = capture
    result = adapter.execute(plan["plan_id"], threading.Event(), lambda _: None)
    assert result["feedback_reached"]
    assert commands and all(command[1] == lower for command in commands)
    with pytest.raises(ValueError, match="outside bounds"):
        adapter.plan("arm", {"shoulder": 0, "elbow": lower - 1e-9})
    body.get_observation = lambda: replace(
        observation(), state={"joint_pos": np.array([0, lower - 0.02])}
    )
    with pytest.raises(ValueError, match="outside bounds"):
        adapter.plan("shoulder_only", {"shoulder": 0}, require_backend=False)
    del body.hold_tolerances
    with pytest.raises(ValueError, match="outside bounds"):
        adapter._measured_start({"shoulder": 0, "elbow": lower - 1e-9})
    body.get_observation = observation
    adapter.close()


def test_stop_deadline_reports_sample_span_and_position_diagnostics():
    import json

    adapter = RobotAdapter(MockEmbodiment(), RobotConfig(stop_timeout_s=0.01))
    adapter.prepare()
    with pytest.raises(RuntimeError, match="stop lacks fresh") as failure:
        adapter.stop()
    evidence = json.loads(str(failure.value).split(": ", 1)[1])
    assert evidence["source_span_s"] < 0.2
    assert evidence["wall_sample_elapsed_s"] >= 0.01
    assert evidence["last_source_time"] >= evidence["first_source_time"]
    assert evidence["position_changes"] == {"shoulder": 0, "elbow": 0}
    adapter.close()


def test_signed_coordinate_plan_executes_device_targets_and_holds_other_joint():
    from lia_robots.core.embodiment import JointCoordinate, Model

    body = MockEmbodiment()
    original = body.model
    body.model = Model(
        original.urdf,
        original.chains,
        (
            JointCoordinate("shoulder", "shoulder", -0.5, 0.1),
            JointCoordinate("elbow", "elbow", 2.0, -0.2),
        ),
    )
    adapter = RobotAdapter(body, RobotConfig(groups={"shoulder_only": ["shoulder"]}))
    adapter.prepare()
    plan = adapter.plan("shoulder_only", {"shoulder": 0.08}, require_backend=False)
    result = adapter.execute(plan["plan_id"], threading.Event(), lambda _: None)
    assert abs(result["feedback"]["positions"]["shoulder"] - 0.08) <= 0.02
    assert result["feedback"]["positions"]["elbow"] == 0
    np.testing.assert_allclose(
        body.model.device_state(body.model.state({"shoulder": 0.08, "elbow": 0}))[
            "shoulder"
        ],
        0.08,
    )
    adapter.stop()
    adapter.close()


def test_invalid_targets_stale_feedback_and_start_or_model_changes_do_not_execute():
    from dataclasses import replace
    from inspect_robots.types import Action
    import time

    body = MockEmbodiment()
    adapter = RobotAdapter(body, RobotConfig())
    adapter.prepare()
    with pytest.raises(ValueError, match="outside bounds"):
        adapter.plan("arm", {"shoulder": 100, "elbow": 0})
    observation = body.get_observation
    body.get_observation = lambda: replace(observation(), state_time=0)
    with pytest.raises(ValueError, match="stale"):
        adapter.observe()
    body.get_observation = observation
    plan = adapter.plan("arm", {"shoulder": 0.2, "elbow": 0})
    body.step(Action(np.array([0.1, 0])))
    time.sleep(0.15)
    with pytest.raises(ValueError, match="start state mismatch"):
        adapter.execute(plan["plan_id"], threading.Event(), lambda _: None)
    body.model = replace(
        body.model,
        urdf=body.model.urdf.replace('name="lia_mock"', 'name="changed"') + "\n",
    )
    with pytest.raises(ValueError, match="model changed"):
        adapter.execute(plan["plan_id"], threading.Event(), lambda _: None)
    adapter.stop()
    adapter.close()


def test_command_submission_without_measured_arrival_times_out():
    from dataclasses import replace

    body = MockEmbodiment()
    adapter = RobotAdapter(
        body,
        RobotConfig(
            operation_timeout_s=0.6, velocity=1, acceleration=10, tolerance=0.001
        ),
    )
    adapter.prepare()
    observation = body.get_observation
    body.get_observation = lambda: replace(
        observation(), state={"joint_pos": np.zeros(2)}
    )
    plan = adapter.plan("arm", {"shoulder": 0.05, "elbow": 0})
    evidence = []
    with pytest.raises(TimeoutError, match="deadline"):
        adapter.execute(plan["plan_id"], threading.Event(), evidence.append)
    feedback = [item for item in evidence if "feedback_reached" in item]
    assert feedback[-1]["submitted"] and feedback[-1]["sequence_complete"]
    assert (
        feedback[-1]["feedback_reached"] is False
        and feedback[-1]["task_success"] is None
    )
    adapter.stop()
    adapter.close()


def test_per_joint_device_tolerance_does_not_relax_other_joint_feedback():
    from dataclasses import replace

    body = MockEmbodiment()
    adapter = RobotAdapter(
        body, RobotConfig(joint_tolerances={"elbow": 1.0}, operation_timeout_s=0.8)
    )
    adapter.prepare()
    plan = adapter.plan("arm", {"shoulder": 0.04, "elbow": 0})
    observation = body.get_observation
    body.get_observation = lambda: replace(
        observation(),
        state={"joint_pos": observation().state["joint_pos"] + np.array([0, 1.0])},
    )
    result = adapter.execute(plan["plan_id"], threading.Event(), lambda _: None)
    assert result["feedback_reached"] and result["feedback"]["tolerances"] == {
        "shoulder": 0.02,
        "elbow": 1.0,
    }
    body.get_observation = observation
    excessive = adapter.plan("arm", {"shoulder": 0.08, "elbow": 0})
    body.get_observation = lambda: replace(
        observation(),
        state={"joint_pos": observation().state["joint_pos"] + np.array([0, 1.01])},
    )
    with pytest.raises(ValueError, match="start state mismatch"):
        adapter.execute(excessive["plan_id"], threading.Event(), lambda _: None)
    body.get_observation = observation
    plan = adapter.plan("arm", {"shoulder": 0.08, "elbow": 0})
    body.get_observation = lambda: replace(
        observation(),
        state={"joint_pos": observation().state["joint_pos"] + np.array([0.03, 0])},
    )
    with pytest.raises(ValueError, match="start state mismatch"):
        adapter.execute(plan["plan_id"], threading.Event(), lambda _: None)
    adapter.stop()
    adapter.close()

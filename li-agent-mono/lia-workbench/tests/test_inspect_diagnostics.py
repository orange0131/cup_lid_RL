from dataclasses import replace

import numpy as np
import pytest
from inspect_robots import (
    ActionSemantics,
    Box,
    EmbodimentInfo,
    ObservationSpace,
    StateField,
    StateSpec,
)
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.scene import Scene
from inspect_robots.types import Action, ActionChunk, Observation, StepResult

import lia_workbench as wb
from lia_workbench.integrations.inspect import episode


class Body:
    def __init__(self, fail=False):
        self.info = EmbodimentInfo(
            "test",
            Box((1,), semantics=ActionSemantics("joint_pos", dim_labels=("joint",))),
            ObservationSpace(state=StateSpec((StateField("joint_pos", (1,)),))),
            control_hz=10.0,
        )
        self.fail, self.stopped = fail, False

    def reset(self, scene, seed=None):
        return Observation(
            state={"joint_pos": np.zeros(1)}, state_time=1.0, extra={"clock_id": "sim"}
        )

    def step(self, action):
        if self.fail:
            raise RuntimeError("driver rejected command")
        return StepResult(
            Observation(
                state={"joint_pos": action.data.copy()},
                state_time=1.1,
                extra={"clock_id": "sim"},
            )
        )

    def stop(self):
        self.stopped = True

    def close(self):
        pass


class Policy:
    def __init__(self, body):
        self.info = PolicyInfo(
            "test", body.info.action_space, body.info.observation_space
        )
        self.config = PolicyConfig()

    def reset(self, scene):
        pass

    def act(self, observation):
        return ActionChunk([Action(np.array([1.0]))])


@pytest.mark.parametrize("failure", [False, True])
def test_action_attempts_approval_and_feedback_have_distinct_evidence(
    tmp_path, failure
):
    class Approver:
        def review(self, action, store):
            return replace(action, data=np.array([0.5]))

    body = Body(failure)
    run = wb.init(dir=tmp_path, review=False)
    try:
        try:
            with episode(
                lambda: body,
                Policy,
                Scene("test", "test"),
                max_steps=1,
                approver=Approver(),
            ) as records:
                for data in records:
                    wb.log(data)
        except RuntimeError as error:
            assert failure and str(error) == "driver rejected command"
    finally:
        wb.finish()
    events = [r.data for r in wb.read_records(run.path)]
    before = next(e for e in events if e["event"] == "approval_started")
    after = next(e for e in events if e["event"] == "approval_completed")
    np.testing.assert_array_equal(before["action"], [1.0])
    np.testing.assert_array_equal(after["action"], [0.5])
    attempt = next(e for e in events if e["event"] == "action_started")
    result = next(
        e
        for e in events
        if e["event"] == ("action_failed" if failure else "action_completed")
    )
    assert attempt["operation_id"] == result["operation_id"]
    assert result["duration_seconds"] >= 0
    assert (
        attempt["before_observation_id"]
        == next(e for e in events if e["event"] == "reset")["observation_id"]
    )
    assert body.stopped
    if not failure:
        step = next(e for e in events if e["event"] == "step")
        assert result["after_observation_id"] == step["observation_id"]

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("inspect_robots")
pytest.importorskip("lia_robots")

from inspect_robots.approver import AutoApprover
from inspect_robots.controller import DefaultController
from inspect_robots.logging.sink import NullSink
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.rollout import rollout
from inspect_robots.scene import Scene
from inspect_robots.types import Action, ActionChunk
from lia_robots.robots.mock import MockEmbodiment
import lia_workbench as wb
from lia_workbench.integrations.inspect import episode


class Body(MockEmbodiment):
    def __init__(self, outcome=None):
        super().__init__(control_hz=1000)
        self.outcome = outcome or {}
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        return replace(super().step(action), **self.outcome)


class Policy:
    def __init__(self, body, meta=None):
        self.info = PolicyInfo(
            "test", body.info.action_space, body.info.observation_space
        )
        self.config = PolicyConfig()
        self.meta = meta or {}

    def reset(self, scene):
        pass

    def act(self, observation):
        return ActionChunk([Action(np.zeros(2), meta=self.meta)])


@pytest.fixture(params=["native", "workbench"])
def run_episode(request, tmp_path):
    def run(body, policy, *, max_steps=3, approver=None, **kwargs):
        scene = Scene("test", "Hold")
        controller = kwargs.pop("controller", None) or DefaultController()
        if request.param == "native":
            try:
                record = rollout(
                    policy,
                    body,
                    scene,
                    max_steps=max_steps,
                    seed=0,
                    epoch=0,
                    controller=controller,
                    approver=approver or AutoApprover(),
                    sink=NullSink(),
                    **kwargs,
                )
            finally:
                body.stop()
                body.close()
            return {
                "steps": len(record.steps),
                "terminated": record.terminated,
                "truncated": record.truncated,
                "termination_reason": record.termination_reason,
            }
        run = wb.init(dir=tmp_path)
        try:
            with episode(
                lambda: body,
                lambda body: policy,
                scene,
                max_steps=max_steps,
                seed=0,
                approver=approver,
                controller=controller,
                **kwargs,
            ) as records:
                for data in records:
                    wb.log(data)
        finally:
            run.finish()
        data = [record.data for record in wb.read_records(run.path)]
        endings = [item for item in data if item["event"] == "episode_end"]
        assert len(endings) == 1
        assert data[-1] == {"event": "stop", "confirmed": True}
        assert all(
            item["terminated"] == body.outcome.get("terminated", False)
            and item["truncated"] == body.outcome.get("truncated", False)
            for item in data
            if item["event"] == "step"
        )
        return {
            key: endings[0][key]
            for key in ("steps", "terminated", "truncated", "termination_reason")
        }

    return run


@pytest.mark.parametrize(
    ("meta", "outcome", "expected"),
    [
        ({}, {}, (3, False, True, "max_steps")),
        ({"request_stop": True}, {}, (1, False, True, "policy_stop")),
        ({"request_stop": True, "stop_reason": "done"}, {}, (1, False, True, "done")),
        (
            {"request_stop": True},
            {"terminated": True, "termination_reason": "goal"},
            (1, True, False, "goal"),
        ),
        (
            {"request_stop": True},
            {"truncated": True, "termination_reason": "timeout"},
            (1, False, True, "timeout"),
        ),
        ({"request_stop": True}, {"truncated": True}, (1, False, True, "truncated")),
    ],
)
def test_episode_end_matches_native_rollout(run_episode, meta, outcome, expected):
    body = Body(outcome)
    result = run_episode(body, Policy(body, meta))
    assert tuple(result.values()) == expected
    assert len(body.actions) == expected[0]


@pytest.mark.parametrize("request_stop", [False, True])
def test_policy_stop_is_captured_before_approval(run_episode, request_stop):
    class Rewrite:
        def review(self, action, store):
            return replace(action, meta={"request_stop": not request_stop})

    body = Body()
    result = run_episode(
        body, Policy(body, {"request_stop": request_stop}), approver=Rewrite()
    )
    assert result["steps"] == (1 if request_stop else 3)
    assert result["termination_reason"] == (
        "policy_stop" if request_stop else "max_steps"
    )


class FeedbackPolicy(Policy):
    def __init__(self, body):
        super().__init__(body)
        self.observed = []

    def act(self, observation):
        self.observed.append(deepcopy(observation.extra))
        return ActionChunk([Action(np.zeros(2)), Action(np.zeros(2))])


def test_context_delivers_feedback_since_last_inference_without_mutating_observations(
    run_episode,
):
    class ContextBody(Body):
        extra = {"sensor": "wrist", "env_step": 99, "approvals": ["original"]}

        def reset(self, scene, *, seed=None):
            return replace(super().reset(scene, seed=seed), extra=self.extra)

        def step(self, action):
            result = super().step(action)
            return replace(
                result, observation=replace(result.observation, extra=self.extra)
            )

    class Approver:
        t = 0

        def review(self, action, store):
            t, self.t = self.t, self.t + 1
            if t in (0, 1, 3):
                meta = (
                    {"clamped": True}
                    if t == 0
                    else {"delta_clamped": True}
                    if t == 1
                    else {}
                )
                return replace(action, meta=meta)
            return action

    class Controller(DefaultController):
        def __init__(self):
            super().__init__()
            self.steps = []

        def next_action(self, policy, observation, t, store):
            self.steps.append(observation.extra["env_step"])
            return super().next_action(policy, observation, t, store)

    body, controller = ContextBody(), Controller()
    policy = FeedbackPolicy(body)
    run_episode(body, policy, max_steps=7, controller=controller, approver=Approver())
    assert controller.steps == list(range(7))
    assert [extra["env_step"] for extra in policy.observed] == [0, 2, 4, 6]
    assert [extra["approvals"] for extra in policy.observed] == [
        [],
        [{"t": 0, "detail": "clamped"}, {"t": 1, "detail": "delta_clamped"}],
        [{"t": 3, "detail": None}],
        [],
    ]
    assert all(
        extra["sensor"] == "wrist" and "operator_messages" not in extra
        for extra in policy.observed
    )
    assert body.extra == {"sensor": "wrist", "env_step": 99, "approvals": ["original"]}


class Input:
    def __init__(self, polls=()):
        self.polls = iter(polls)
        self.begun, self.ended = 0, 0

    def begin_trial(self):
        self.begun += 1

    def poll(self):
        from inspect_robots.console import ConsolePoll

        return next(self.polls, ConsolePoll())

    def end_trial(self):
        self.ended += 1


def test_operator_messages_accumulate_until_inference_then_clear(run_episode):
    from inspect_robots.console import ConsolePoll

    operator = Input(
        [
            ConsolePoll(messages=("first",), sources=("voice",)),
            ConsolePoll(messages=("second",)),
            ConsolePoll(messages=("third",)),
        ]
    )
    body = Body()
    policy = FeedbackPolicy(body)
    run_episode(body, policy, max_steps=5, operator_input=operator)
    assert [extra["operator_messages"] for extra in policy.observed] == [
        [{"t": 0, "text": "first", "source": "voice"}],
        [
            {"t": 1, "text": "second", "source": "console"},
            {"t": 2, "text": "third", "source": "console"},
        ],
        [],
    ]
    assert operator.begun == operator.ended == 1


def test_operator_end_does_not_send_another_action(run_episode):
    from inspect_robots.console import ConsolePoll, EndRequest
    from inspect_robots.types import OPERATOR_END

    operator = Input(
        [ConsolePoll(), ConsolePoll(end=EndRequest(verdict="success", note="done"))]
    )
    body = Body()
    result = run_episode(body, Policy(body), operator_input=operator)
    assert tuple(result.values()) == (1, True, False, OPERATOR_END)
    assert len(body.actions) == 1 and operator.ended == 1


@pytest.mark.parametrize("failure", ["begin_trial", "poll"])
def test_operator_failure_disables_input_without_failing_episode(
    run_episode, failure, monkeypatch
):
    operator = Input()

    def fail():
        raise RuntimeError("input disconnected")

    monkeypatch.setattr(operator, failure, fail)
    body = Body()
    with pytest.warns(RuntimeWarning, match="input disconnected"):
        result = run_episode(body, FeedbackPolicy(body), operator_input=operator)
    assert result["termination_reason"] == "max_steps"
    assert operator.ended >= 1

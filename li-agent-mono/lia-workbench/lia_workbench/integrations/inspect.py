"""Inspect Observation conversion; imported only by callers using Inspect."""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import fields, replace
import warnings
import time
import uuid

from inspect_robots.types import Observation

_FIELDS = ("images", "state", "instruction", "image_times", "state_time", "extra")


@contextmanager
def _operation(log, kind, operation_id, **details):
    log({"event": kind + "_started", "operation_id": operation_id, **details})
    started = time.monotonic()
    result = {}
    try:
        yield result
    except Exception as error:
        try:
            log(
                {
                    "event": kind + "_failed",
                    "operation_id": operation_id,
                    **details,
                    "duration_seconds": time.monotonic() - started,
                    "error": str(error),
                }
            )
        except Exception:
            pass
        raise
    else:
        log(
            {
                "event": kind + "_completed",
                "operation_id": operation_id,
                **details,
                **result,
                "duration_seconds": time.monotonic() - started,
            }
        )


def observation_data(observation: Observation) -> dict:
    """Return field references; Recorder.log takes the independent snapshot."""
    if not isinstance(observation, Observation):
        raise TypeError("expected an Inspect Observation")
    if {field.name for field in fields(Observation)} != set(_FIELDS):
        raise ValueError(
            "Inspect Observation fields changed; update the Inspect adapter"
        )
    return {name: getattr(observation, name) for name in _FIELDS}


def observation_from_data(data: Mapping) -> Observation:
    if not isinstance(data, Mapping) or set(data) != set(_FIELDS):
        raise ValueError("expected the six Inspect Observation fields")
    return Observation(**data)


class _OperatorInput:
    def __init__(self, source):
        self.source = source

    def call(self, method):
        if self.source is not None:
            try:
                return getattr(self.source, method)()
            except Exception as error:
                self.close()
                warnings.warn(
                    f"Operator input disabled: {error}", RuntimeWarning, stacklevel=2
                )
        return None

    def close(self):
        source, self.source = self.source, None
        try:
            end = getattr(source, "end_trial", None)
            if callable(end):
                end()
        except Exception as error:
            warnings.warn(
                f"Operator input cleanup failed: {error}", RuntimeWarning, stacklevel=2
            )


@contextmanager
def episode(
    make_body,
    make_policy,
    scene,
    *,
    max_steps=200,
    seed=None,
    controller=None,
    approver=None,
    operator_input=None,
):
    """Prepare one Inspect episode; yield records and always stop/close its body."""
    import time
    import numpy as np
    from inspect_robots.compat import assert_compatible
    from inspect_robots.controller import DefaultController, _INFER_KEY
    from inspect_robots.types import OPERATOR_END
    from lia_workbench import log
    from lia_workbench.execution import cancelled

    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    body, policy = make_body(), None
    operator = _OperatorInput(operator_input)
    try:
        if cancelled():
            yield iter(())
            return
        policy = make_policy(body)
        assert_compatible(policy, body)
        controller = controller or DefaultController(
            replan_interval=policy.config.replan_interval
        )
        if cancelled():
            yield iter(())
            return
        policy.reset(scene)
        if cancelled():
            yield iter(())
            return
        observation = body.reset(scene, seed=seed)
        episode_id = uuid.uuid4().hex
        log(
            {
                "event": "reset",
                "observation_id": episode_id + ":observation:0",
                "observation": observation_data(observation),
            }
        )
        operator.call("begin_trial")

        def records():
            nonlocal observation
            store = {}
            approvals, messages = [], []
            last_approval, last_message = 0, 0
            steps, terminated, truncated, reason = 0, False, False, None
            judgement, note = None, None
            for step in range(max_steps):
                if cancelled():
                    return
                poll = operator.call("poll")
                if poll is not None:
                    for i, text in enumerate(poll.messages):
                        source = poll.sources[i] if i < len(poll.sources) else "console"
                        message = {"t": step, "text": text, "source": source}
                        messages.append(message)
                        log({"event": "operator_message", **message})
                    if poll.end is not None:
                        terminated, reason = True, OPERATOR_END
                        judgement = poll.end.verdict
                        note = poll.end.note if judgement is not None else None
                        break
                extra = {
                    **observation.extra,
                    "env_step": step,
                    "approvals": [dict(item) for item in approvals[last_approval:]],
                }
                if operator_input is not None:
                    extra["operator_messages"] = [
                        dict(item) for item in messages[last_message:]
                    ]
                previous_inferences = len(store.get(_INFER_KEY, []))
                started = time.monotonic()
                before_id = f"{episode_id}:observation:{step}"
                after_id = f"{episode_id}:observation:{step + 1}"
                operation_id = f"{episode_id}:{step}"
                with _operation(
                    log,
                    "controller",
                    operation_id + ":controller",
                    env_step=step,
                    before_observation_id=before_id,
                ):
                    action = controller.next_action(
                        policy, replace(observation, extra=extra), step, store
                    )
                elapsed = time.monotonic() - started
                if len(store.get(_INFER_KEY, [])) > previous_inferences:
                    last_approval, last_message = len(approvals), len(messages)
                if cancelled():
                    return
                requested_stop = bool(action.meta.get("request_stop"))
                stop_reason = str(action.meta.get("stop_reason", "policy_stop"))
                if approver is not None:
                    with _operation(
                        log,
                        "approval",
                        operation_id + ":approval",
                        env_step=step,
                        action=np.asarray(action.data).copy(),
                        action_meta=dict(action.meta),
                    ) as approval:
                        reviewed = approver.review(action, store)
                        approval.update(
                            action=reviewed.data, action_meta=dict(reviewed.meta)
                        )
                    if reviewed is not action:
                        flags = [
                            key
                            for key in ("clamped", "delta_clamped")
                            if reviewed.meta.get(key)
                        ]
                        feedback = {"t": step, "detail": ", ".join(flags) or None}
                        approvals.append(feedback)
                        log({"event": "approval", "modified": True, **feedback})
                    action = reviewed
                values = np.asarray(action.data)
                space = body.info.action_space
                if values.shape != space.shape or not np.isfinite(values).all():
                    raise ValueError(
                        "policy returned invalid action shape or non-finite values"
                    )
                if (space.low is not None and np.any(values < space.low)) or (
                    space.high is not None and np.any(values > space.high)
                ):
                    raise ValueError("policy action is outside the embodiment limits")
                if cancelled():
                    return
                started = time.monotonic()
                with _operation(
                    log,
                    "action",
                    operation_id + ":action",
                    env_step=step,
                    before_observation_id=before_id,
                    action=values,
                    action_meta=dict(action.meta),
                ) as action_result:
                    result = body.step(action)
                    action_result["after_observation_id"] = after_id
                step_seconds = time.monotonic() - started
                observation = result.observation
                steps += 1
                yield {
                    "event": "step",
                    "action": values,
                    "action_meta": dict(action.meta),
                    "env_step": step,
                    "observation_id": after_id,
                    "before_observation_id": before_id,
                    "action_operation_id": operation_id + ":action",
                    "step_seconds": step_seconds,
                    "observation": observation_data(observation),
                    "reward": result.reward,
                    "terminated": result.terminated,
                    "truncated": result.truncated,
                    "termination_reason": result.termination_reason,
                    "info": dict(result.info),
                    "controller_seconds": elapsed,
                }
                if result.terminated:
                    terminated, reason = True, result.termination_reason
                    break
                if result.truncated:
                    truncated, reason = True, result.termination_reason or "truncated"
                    break
                if requested_stop:
                    truncated, reason = True, stop_reason
                    break
            else:
                truncated, reason = True, "max_steps"
            yield {
                "event": "episode_end",
                "steps": steps,
                "terminated": terminated,
                "truncated": truncated,
                "termination_reason": reason,
                "operator_judgement": judgement,
                "operator_note": note,
            }

        yield records()
    finally:
        try:
            try:
                body.stop()
            except BaseException as error:
                try:
                    log({"event": "stop", "confirmed": False, "error": str(error)})
                finally:
                    raise
            else:
                log({"event": "stop", "confirmed": True})
        finally:
            try:
                operator.close()
            finally:
                try:
                    if policy is not None and callable(getattr(policy, "close", None)):
                        policy.close()
                finally:
                    body.close()

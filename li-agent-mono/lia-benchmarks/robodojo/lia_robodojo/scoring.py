"""Pure readers of native outcomes recorded in Inspect TrialRecord."""

from dataclasses import dataclass
import math

from inspect_robots import Score
from inspect_robots.registry import scorer


def recorded_outcome(record, target=None):
    if record.status != "success" or not record.steps:
        raise ValueError(
            "an incomplete or errored RoboDojo trial cannot receive a policy score"
        )
    outcome = record.steps[-1].result.info["robodojo"]
    if not outcome["complete"] or not (record.terminated or record.truncated):
        raise ValueError(
            "native termination was not recorded; smoke cutoffs are not benchmark results"
        )
    if outcome["policy_actions"] != len(record.steps):
        raise ValueError(
            "native policy action count differs from the recorded trajectory"
        )
    if target is not None:
        if target.kind != "robodojo_native" or any(
            outcome[k] != v for k, v in target.spec.items()
        ):
            raise ValueError("native outcome does not belong to the target scene")
    score = float(outcome["score"])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("recorded native detail score is outside 0..1")
    if outcome["success"] and score != 1.0:
        raise ValueError("a native success must have detail score 1.0")
    if bool(outcome["terminated"]) != bool(record.terminated) or bool(
        outcome["truncated"]
    ) != bool(record.truncated):
        raise ValueError("native and Inspect terminal status disagree")
    return outcome


@dataclass(frozen=True)
class NativePartialScore:
    name: str = "robodojo_partial_score"

    def __call__(self, record, target):
        outcome = recorded_outcome(record, target)
        return Score(
            float(outcome["score"]), explanation="native RoboDojo partial score (0..1)"
        )


@dataclass(frozen=True)
class NativeSuccess:
    name: str = "robodojo_success"

    def __call__(self, record, target):
        return Score(
            float(recorded_outcome(record, target)["success"]),
            explanation="native RoboDojo success flag",
        )


@scorer("robodojo_partial_score")
def partial_score():
    return NativePartialScore()


@scorer("robodojo_success")
def success():
    return NativeSuccess()

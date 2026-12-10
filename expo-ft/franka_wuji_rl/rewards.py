import select
import sys
from collections.abc import Callable
from typing import Protocol, TextIO

from .types import RewardContext, Verdict


class RewardJudge(Protocol):
    def judge(self, context: RewardContext) -> Verdict: ...


class HumanReward:
    """Poll a terminal line without waiting for an operator after every step."""

    def __init__(self, read_line: Callable[[], str | None] | None = None, *, stream: TextIO | None = None):
        self._stream = stream or sys.stdin
        self._read_line = read_line or self._poll

    def _poll(self):
        if not select.select([self._stream], [], [], 0)[0]:
            return None
        line = self._stream.readline()
        if not line:
            raise EOFError("reward input closed; run in an interactive terminal or supply a reward judge")
        return line

    def judge(self, context):
        line = self._read_line()
        command = line.strip().lower() if line is not None else ""
        if command in {"1", "success"}:
            return Verdict(1.0, terminated=True, success=True, reason="human_success")
        if command in {"2", "failure"}:
            return Verdict(terminated=True, reason="human_failure")
        if command in {"q", "abort"}:
            return Verdict(truncated=True, reason="human_abort")
        if command not in {"", "3", "continue"}:
            print("Reward: 1=success, 2=failure, 3=continue, q=abort episode (then Enter)", file=sys.stderr)
        return Verdict()


class LLMReward:
    """Inject a model-specific judge; credentials, prompts and timeouts belong to it."""

    def __init__(self, evaluate: Callable[[RewardContext], Verdict]):
        if not callable(evaluate):
            raise TypeError("LLM evaluator must be callable")
        self._evaluate = evaluate

    def judge(self, context):
        result = self._evaluate(context)
        if not isinstance(result, Verdict):
            raise TypeError("LLM evaluator must return Verdict, not unvalidated text or a dictionary")
        return result

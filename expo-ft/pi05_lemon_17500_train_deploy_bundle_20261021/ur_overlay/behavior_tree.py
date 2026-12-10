"""轻量行为树实现，避免第一版额外依赖 py_trees。"""

from __future__ import annotations

from enum import Enum
from typing import Any, Callable, Iterable, List


class Status(str, Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


class Behavior:
    def tick(self, context: Any) -> Status:
        raise NotImplementedError


class Action(Behavior):
    def __init__(self, name: str, function: Callable[[Any], None]):
        self.name = name
        self.function = function

    def tick(self, context: Any) -> Status:
        print(f"[行为树] {self.name}", flush=True)
        try:
            self.function(context)
            print(f"[行为树] {self.name} 完成", flush=True)
            return Status.SUCCESS
        except Exception as exc:
            print(f"[行为树] {self.name} 失败: {exc}", flush=True)
            return Status.FAILURE


class Sequence(Behavior):
    def __init__(self, name: str, children: Iterable[Behavior]):
        self.name = name
        self.children: List[Behavior] = list(children)

    def tick(self, context: Any) -> Status:
        for child in self.children:
            if child.tick(context) != Status.SUCCESS:
                print(f"[行为树] Sequence {self.name} 失败", flush=True)
                return Status.FAILURE
        print(f"[行为树] Sequence {self.name} 完成", flush=True)
        return Status.SUCCESS

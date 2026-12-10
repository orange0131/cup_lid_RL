from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from lia_policies.lemon_cut.perception import Perception


def ready(value):
    future = Future()
    future.set_result(value)
    return future


@pytest.mark.parametrize("status", [4, 5, 6, 0])
def test_lost_acceptance_uses_goal_id_and_requires_terminal_result(status, monkeypatch):
    import sys

    class CancelRequest:
        def __init__(self):
            self.goal_info = SimpleNamespace(goal_id=None)

    monkeypatch.setitem(sys.modules, "action_msgs", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "action_msgs.srv",
        SimpleNamespace(CancelGoal=SimpleNamespace(Request=CancelRequest)),
    )
    SegmentByText = SimpleNamespace(
        Impl=SimpleNamespace(GetResultService=SimpleNamespace(Request=SimpleNamespace))
    )
    calls, destroyed = [], []
    goal_id = SimpleNamespace(uuid=list(range(16)))

    def client(kind, name):
        def call(request):
            calls.append((name, request))
            return ready(SimpleNamespace(status=status))

        return SimpleNamespace(wait_for_service=lambda **kw: True, call_async=call)

    instance = Perception.__new__(Perception)
    instance.node = SimpleNamespace(
        create_client=client, destroy_client=destroyed.append
    )
    instance.timeout_s = 0.1
    record = {"name": "/segment", "kind": SegmentByText, "goal_id": goal_id}
    if status == 0:
        with pytest.raises(RuntimeError, match="unknown"):
            instance._cancel_unacknowledged(record)
    else:
        instance._cancel_unacknowledged(record)
    assert calls[0][0] == "/segment/_action/cancel_goal"
    assert calls[0][1].goal_info.goal_id == goal_id
    assert calls[1][0] == "/segment/_action/get_result"
    assert calls[1][1].goal_id == goal_id
    assert len(destroyed) == 2

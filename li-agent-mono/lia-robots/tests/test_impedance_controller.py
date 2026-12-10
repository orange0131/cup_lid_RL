from concurrent.futures import Future
from types import SimpleNamespace as NS

import pytest

from lia_robots.robots import impedance_controller as module


def setup_call(monkeypatch, replies):
    clock = [0.0]
    calls, removed, destroyed, deadlines = [], [], [], []

    def request(_):
        future = Future()
        if replies[len(calls)]:
            future.set_result("response")
        calls.append(future)
        return future

    client = NS(
        wait_for_service=lambda **_: True,
        call_async=request,
        remove_pending_request=removed.append,
    )
    node = NS(
        create_client=lambda service, endpoint: client, destroy_client=destroyed.append
    )

    def wait(future, deadline):
        deadlines.append(deadline)
        if future.done():
            return future.result()
        clock[0] = deadline
        raise TimeoutError("lost DDS response")

    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module, "_wait", wait)
    owner = module.ImpedanceController()
    owner._ros, owner.namespace = NS(node=node), "/left"
    return owner, calls, removed, destroyed, deadlines


def test_readonly_query_retries_lost_response_within_original_deadline(monkeypatch):
    owner, calls, removed, destroyed, deadlines = setup_call(monkeypatch, [False, True])
    assert owner._call(object, "list_controllers", object()) == "response"
    assert len(calls) == 2 and calls[0].cancelled()
    assert removed == [calls[0]] and len(destroyed) == 1
    assert deadlines == [2.0, 4.0]


@pytest.mark.parametrize(
    "verb", ["switch_controller", "load_controller", "configure_controller"]
)
def test_mutating_requests_are_not_retried_after_missing_response(monkeypatch, verb):
    owner, calls, removed, destroyed, deadlines = setup_call(monkeypatch, [False])
    with pytest.raises(TimeoutError, match="outcome unknown; not retried"):
        owner._call(object, verb, object())
    assert len(calls) == len(removed) == len(destroyed) == 1
    assert deadlines == [4.0]


def test_readonly_retry_stops_at_original_four_second_budget(monkeypatch):
    owner, calls, removed, destroyed, deadlines = setup_call(
        monkeypatch, [False, False]
    )
    with pytest.raises(TimeoutError, match="/left/controller_manager/list_controllers"):
        owner._call(object, "list_controllers", object())
    assert len(calls) == len(removed) == 2 and len(destroyed) == 1
    assert deadlines == [2.0, 4.0]

from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace as NS
import sys

import numpy as np
import pytest

from lia_policies.lemon_cut.perception import Perception
from lia_policies.lemon_cut.policy import PolicyCancelled


def ready(value):
    future = Future()
    future.set_result(value)
    return future


def pose_goal(**kwargs):
    assert isinstance(kwargs["timeout_sec"], float)
    return NS(**kwargs)


@pytest.fixture
def perception(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "lia_interfaces.action",
        NS(SegmentByText=NS(Goal=NS), EstimateObjectPose=NS(Goal=pose_goal)),
    )
    monkeypatch.setitem(sys.modules, "rclpy.duration", NS(Duration=NS))
    monkeypatch.setitem(
        sys.modules, "rclpy.time", NS(Time=NS(from_msg=lambda stamp: stamp))
    )
    stamp = NS(sec=5, nanosec=0)
    header = NS(stamp=stamp, frame_id="lia_root")
    mask = NS(header=header, width=10, height=10)
    position = NS(x=0.1, y=0.2, z=0.3)
    hypothesis = NS(hypothesis=NS(score=0.9), pose=NS(pose=NS(position=position)))
    detection = NS(header=header, results=[hypothesis])
    segment = NS(segmentation_mask=mask, detection=detection)
    estimate = NS(
        detections=NS(detections=[detection]), valid_depth_points=5, mask_pixels=10
    )
    instance = Perception.__new__(Perception)
    instance.timeout_s, instance.inference_timeout_s, instance.max_capture_age_s = (
        1.0,
        3.0,
        2.0,
    )
    observed = NS(state_time=4.0, extra={"clock_id": "ros"})
    current = NS(time_ns=6_000_000_000, id="ros")
    current.now_ns = lambda: current.time_ns
    instance.clock = current
    instance.cancelled = Event()
    calls, transforms, events = [], [], []

    def action(kind, name, goal, timeout):
        calls.append(goal)
        return segment if name.endswith("sam3_segment_by_text") else estimate

    instance._action, instance.on_event = action, events.append

    def lookup(output, source, time, **kwargs):
        transforms.append((output, source, time))
        return NS(
            transform=NS(
                translation=NS(x=0.0, y=0.0, z=0.0),
                rotation=NS(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        )

    instance.buffer = NS(lookup_transform=lookup)
    return instance, observed, current, estimate, calls, transforms, events


def test_resolve_uses_capture_time_and_new_request_ids_each_episode(perception, data):
    instance, observed, _, _, calls, transforms, events = perception
    instance.timeout_s = 1
    first = instance.resolve(data.config, observed)
    second = instance.resolve(data.config, observed)
    assert set(first) == {
        "lemon_pregrasp",
        "lemon_grasp",
        "lemon_lift",
        "knife_above",
        "knife_pregrasp",
        "knife_grasp",
        "knife_lift",
    }
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert all(time.sec == 5 and time.nanosec == 0 for _, _, time in transforms)
    assert calls[0].command_id.split(":")[0] == calls[1].command_id.split(":")[0]
    assert calls[0].command_id != calls[2].command_id
    assert all(
        event["capture_ns"] == 5_000_000_000
        for event in events
        if "capture_ns" in event
    )
    assert sum(event["event"] == "perception_resolved" for event in events) == 2


@pytest.mark.parametrize("fault", ["clock", "stale", "stamp", "depth", "center"])
def test_resolve_rejects_invalid_capture_before_publishing_targets(
    perception, data, fault
):
    instance, observed, current, estimate, _, _, events = perception
    detection = estimate.detections.detections[0]
    if fault == "clock":
        current.id = "another"
    elif fault == "stale":
        current.time_ns = 10_000_000_000
    elif fault == "stamp":
        detection.header = NS(stamp=NS(sec=4, nanosec=0), frame_id="lia_root")
    elif fault == "depth":
        estimate.valid_depth_points = 0
    else:
        detection.results[0].pose.pose.position.x = float("nan")
    with pytest.raises(ValueError):
        instance.resolve(data.config, observed)
    assert not any(event["event"] == "perception_resolved" for event in events)
    assert events[-1]["event"] == "perception_failed"


def test_perception_wait_raises_policy_cancellation(perception):
    instance, *_ = perception
    instance.cancelled.set()
    with pytest.raises(PolicyCancelled):
        instance._wait(Future(), 0.1)


@pytest.mark.parametrize("failure", [None, "cancel", "executor", "client"])
def test_close_cancels_pending_goal_before_stopping_ros_resources(failure):
    instance = Perception.__new__(Perception)
    calls = []
    result = Future()

    def cancel():
        calls.append("cancel")
        if failure == "cancel":
            raise RuntimeError("cancel failed")
        result.set_result(NS(status=5))
        return ready(None)

    handle = NS(accepted=True, cancel_goal_async=cancel)
    instance.goals = [dict(accepted=ready(handle), handle=handle, result=result)]

    def release(name):
        calls.append(name)
        if failure == name:
            raise RuntimeError(name + " failed")

    instance.clients = [NS(destroy=lambda: release("client"))]
    instance.timeout_s = 0.1
    instance.executor = NS(shutdown=lambda **kwargs: release("executor"))
    instance.thread = NS(
        join=lambda **kwargs: calls.append("thread"), is_alive=lambda: False, ident=1
    )
    instance.node = NS(destroy_node=lambda: calls.append("node"))
    instance.context = NS(
        ok=lambda: True,
        shutdown=lambda: calls.append("context"),
        try_shutdown=lambda: calls.append("context"),
    )
    if failure is not None:
        with pytest.raises(RuntimeError, match=failure + " failed"):
            instance.close()
    else:
        instance.close()
    assert calls == ["cancel", "executor", "thread", "client", "node", "context"]


def test_constructor_failure_releases_ros_node_and_context(monkeypatch):
    calls = []
    context = NS(try_shutdown=lambda: calls.append("context"))
    node = NS(destroy_node=lambda: calls.append("node"))

    def listener(*args):
        raise RuntimeError("listener failed")

    for name, module in {
        "rclpy": NS(init=lambda **kwargs: None),
        "rclpy.context": NS(Context=lambda: context),
        "rclpy.node": NS(Node=lambda *args, **kwargs: node),
        "rclpy.parameter": NS(Parameter=lambda *args, **kwargs: None),
        "rclpy.executors": NS(SingleThreadedExecutor=lambda: None),
        "tf2_ros": NS(Buffer=lambda: None, TransformListener=listener),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    with pytest.raises(RuntimeError, match="listener failed"):
        Perception(clock=NS(id="ros"))
    assert calls == ["node", "context"]


def test_perception_diagnostics_keep_request_and_failure(perception, data):
    instance, observed, _, _, _, _, events = perception

    def fail(*args, **kwargs):
        raise TimeoutError("segment timeout")

    instance._action = fail
    with pytest.raises(TimeoutError, match="segment timeout"):
        instance.resolve(data.config, observed)
    started = next(e for e in events if e["event"] == "segment_started")
    failed = next(e for e in events if e["event"] == "segment_failed")
    assert started["operation_id"] == failed["operation_id"]
    assert failed["duration_seconds"] >= 0
    assert events[-1]["event"] == "perception_failed"

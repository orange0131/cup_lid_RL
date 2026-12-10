from types import SimpleNamespace as NS

import numpy as np
import pytest

from lia_policies.pi05_single_franka.guidance import RtcReference
from lia_policies.pi05_single_franka.rtc import TimedPlan
from lia_policies.pi05_single_franka.sharpa_transport import SharpaPrefixClient
from lia_policies.pi05_single_franka.transport import SingleFrankaClient


def client(monkeypatch):
    metadata = dict(
        contract=dict(
            rtc_prefix_protocol=1, rtc_prefix_max_steps=10, rtc_inference_budget_s=0.12
        )
    )
    monkeypatch.setattr(
        SingleFrankaClient,
        "__init__",
        lambda self, *a, **kw: setattr(self, "metadata", metadata),
    )
    return SharpaPrefixClient("test://prefix")


def test_29d_prefix_uses_named_body_coordinates_and_the_committed_trajectory():
    names = tuple(f"joint{i}" for i in range(29))
    cfg = NS(
        joint_names=names, horizon=50, control_hz=30, lead_time_s=0.05, refill_ratio=0.8
    )
    reference = RtcReference(cfg, names[::-1])
    q = np.arange(29) * 0.01
    plan = TimedPlan(
        np.array([0.0, 0.45]),
        np.tile(q, (2, 1)),
        0.0,
        {},
        start_at_s=10.0,
        refill_after_s=8 / 30 * 0.8,
    )
    actions = np.zeros((50, 29))
    reference.commit(
        plan, actions, dict(source_state_time_s=100.0, inference_id="accepted"), 10.0
    )
    context = reference.context(
        dict(source_state_time_s=100.1),
        source_now=100.11,
        monotonic_now=10.11,
        inference_budget_s=0.12,
    )
    assert context["reference_actions"].shape == (50, 29)
    np.testing.assert_allclose(
        context["reference_actions"][:7], np.tile(q[::-1], (7, 1))
    )
    assert 1 <= context["delay_steps"] <= 10
    actions[:] = 1
    assert context["source_inference_id"] == "accepted"


def test_client_sends_context_and_requires_matching_physical_prefix(monkeypatch):
    instance = client(monkeypatch)
    reference = np.tile(np.arange(29) * 0.01, (50, 1))
    instance.context_provider = lambda receipt, budget: dict(
        protocol=1,
        has_previous=True,
        reference_actions=reference,
        delay_steps=8,
        source_inference_id="accepted",
    )
    sent = []

    def infer(request):
        sent.append(request)
        return dict(
            actions=reference.copy(),
            rtc_prefix=dict(
                protocol=1,
                algorithm="trained_clean_prefix",
                conditioned=True,
                prefix_length=8,
                source_inference_id="accepted",
                source_state_time_s=100.0,
            ),
        )

    instance.infer = infer
    receipt = dict(source_state_time_s=100.0)
    instance.infer_with_context({"test": 1}, receipt)
    assert sent[0]["rtc_prefix_context"]["reference_actions"] is reference
    assert receipt["rtc_prefix_request"]["delay_steps"] == 8
    valid = infer
    instance.infer = lambda request: {**valid(request), "actions": reference + 0.01}
    with pytest.raises(ValueError, match="absolute reference"):
        instance.infer_with_context({}, receipt)
    instance.infer = lambda request: {**valid(request), "rtc_prefix": {}}
    with pytest.raises(ValueError, match="acknowledgement"):
        instance.infer_with_context({}, receipt)


def test_fixed_trained_prefix_is_independent_of_predicted_latency():
    names = tuple(f"joint{i}" for i in range(29))
    cfg = NS(
        joint_names=names, horizon=50, control_hz=30, lead_time_s=0.05, refill_ratio=0.8
    )
    reference = RtcReference(cfg, names, prefix_steps=10)
    plan = TimedPlan(
        np.array([0.0, 0.45]), np.zeros((2, 29)), 0.0, {}, refill_after_s=8 / 30 * 0.8
    )
    reference.commit(
        plan,
        np.zeros((50, 29)),
        dict(source_state_time_s=100.0, inference_id="old"),
        10.0,
    )
    for budget in (0.08, 0.4):
        context = reference.context(
            dict(source_state_time_s=100.1),
            source_now=100.11,
            monotonic_now=10.11,
            inference_budget_s=budget,
        )
        assert context["delay_steps"] == 10
    assert context["predicted_delay_steps"] > 10


def test_first_chunk_has_explicit_zero_prefix_and_overrun_is_not_clamped(monkeypatch):
    instance = client(monkeypatch)
    sent = []
    instance.infer = lambda request: sent.append(request) or dict(
        actions=np.zeros((50, 29)),
        rtc_prefix=dict(
            protocol=1,
            algorithm="trained_clean_prefix",
            conditioned=False,
            prefix_length=0,
            source_inference_id=None,
            source_state_time_s=100.0,
        ),
    )
    instance.infer_with_context({}, dict(source_state_time_s=100.0))
    assert not sent[0]["rtc_prefix_context"]["has_previous"]
    instance.context_provider = lambda *a: dict(
        protocol=1, has_previous=True, delay_steps=11
    )
    with pytest.raises(ValueError, match="training range"):
        instance.infer_with_context({}, dict(source_state_time_s=100.0))
    assert len(sent) == 1

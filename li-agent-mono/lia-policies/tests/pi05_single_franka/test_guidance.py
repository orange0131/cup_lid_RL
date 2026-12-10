from dataclasses import replace
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from lia_policies.pi05_single_franka.expo_transport import ExpoInferenceMailbox
from lia_policies.pi05_single_franka.guidance import RtcReference
from lia_policies.pi05_single_franka.protocol import JOINT_NAMES, SingleFrankaConfig
from lia_policies.pi05_single_franka.rtc import TimedPlan


def reference():
    cfg = SingleFrankaConfig(
        checkpoint_ref="test", execute_steps=8, lead_time_s=0.05, refill_ratio=0.8
    )
    return RtcReference(cfg, JOINT_NAMES)


def test_time_alignment_overlays_submitted_path_and_future_raw_tail():
    ref = reference()
    plan = TimedPlan(
        np.array([0.0, 0.4]), np.array([[0.0] * 7, [0.4] * 7]), 0.0, {}, start_at_s=10.0
    )
    actions = np.tile(np.arange(1, 51)[:, None] * 0.05, (1, 7))
    ref.commit(plan, actions, dict(source_state_time_s=100.0, inference_id="old"), 10.0)
    context = ref.context(
        dict(source_state_time_s=100.1),
        source_now=100.2,
        monotonic_now=10.2,
        inference_budget_s=0.1,
    )
    assert context["delay_steps"] == 7
    assert context["overlap_steps"] == 48
    np.testing.assert_allclose(
        context["reference_actions"][:6, 0], np.arange(3, 9) * 0.05
    )
    assert context["reference_actions"][6, 0] == pytest.approx(0.4)
    assert context["reference_actions"][9, 0] == pytest.approx(0.6)
    assert context["source_inference_id"] == "old"
    ref.clear()
    assert not ref.context({}, source_now=0, monotonic_now=0, inference_budget_s=0.1)[
        "has_previous"
    ]


def test_only_accepted_snapshot_and_named_joint_order_are_used():
    ref = reference()
    ref.indices = list(reversed(range(7)))
    plan = TimedPlan(np.array([0.0, 0.4]), np.tile(np.arange(7), (2, 1)), 0.0, {})
    ref.commit(
        plan,
        np.zeros((50, 7)),
        dict(source_state_time_s=100.0, inference_id="old"),
        10.0,
    )
    ctx = ref.context(
        dict(source_state_time_s=100.0),
        source_now=100.0,
        monotonic_now=10.0,
        inference_budget_s=0.1,
    )
    np.testing.assert_array_equal(ctx["reference_actions"][0], np.arange(7)[::-1])
    with pytest.raises(TimeoutError, match="exhausted"):
        ref.context(
            dict(source_state_time_s=102.4),
            source_now=102.4,
            monotonic_now=12.4,
            inference_budget_s=0.2,
        )


def test_guidance_mailbox_requires_acknowledgement_and_preserves_context():
    mailbox = ExpoInferenceMailbox(dict(rtc_guidance_protocol=1))
    mailbox.context_provider = lambda receipt, budget: dict(
        protocol=1, has_previous=False
    )
    replies = []
    worker = threading.Thread(
        target=lambda: replies.append(mailbox.infer_with_context({}, {}))
    )
    worker.start()
    with mailbox.condition:
        assert mailbox.condition.wait_for(
            lambda: mailbox.pending is not None, timeout=2
        )
    pending = mailbox.poll()
    with pytest.raises(ValueError, match="acknowledgement"):
        mailbox.deliver(pending["request_id"], np.zeros((50, 7)))
    info = dict(protocol=1, algorithm="original_rtc_vjp_soft_mask", guided=False)
    mailbox.deliver(pending["request_id"], np.zeros((50, 7)), info)
    worker.join(2)
    assert not worker.is_alive()
    assert replies[0]["rtc_guidance"] == info
    with pytest.raises(RuntimeError, match="timestamps"):
        mailbox.infer({})

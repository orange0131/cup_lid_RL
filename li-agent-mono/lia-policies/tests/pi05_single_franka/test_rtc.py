from types import SimpleNamespace as NS

import numpy as np
import pytest

from lia_policies.pi05_single_franka.protocol import JOINT_NAMES, SingleFrankaConfig
from lia_policies.pi05_single_franka.rtc import RtcController


Q = np.array([0.0, 0.5, -0.5, -1.5, -1.0, 2.5, 1.5])


def controller(*, align_source_time=False, max_step=0.025, **kwargs):
    return RtcController(
        SingleFrankaConfig("test://7499", **kwargs),
        NS(
            semantics=NS(dim_labels=JOINT_NAMES, max_step=(max_step,) * 7),
            low=np.full(7, -4),
            high=np.full(7, 5),
        ),
        started_at=100.0,
        align_source_time=align_source_time,
    )


def ready(age=0.0, target=Q + 0.1):
    return np.tile(target, (50, 1)), {"inference_id": "test"}, 100.0 - age


def test_rtc_times_drop_densification_and_refill_match_original():
    rtc = controller(speed_scale=0.25, execute_steps=12)
    plan, rejection = rtc.prepare(ready(age=0.7), Q, 100.0)
    assert rejection is None
    assert plan.metadata["drop_steps"] == 4
    assert plan.metadata["execute_steps"] == 12
    assert plan.times[0] == 0.0
    assert plan.duration_s == pytest.approx(2.42)
    np.testing.assert_array_equal(plan.positions[0], Q)
    assert np.max(np.abs(np.diff(plan.positions, axis=0))) <= 0.05 + 1e-12
    for index in range(1, 13):
        knot = np.flatnonzero(np.isclose(plan.times, index * 0.2))[-1]
        np.testing.assert_allclose(plan.positions[knot], Q + 0.1)
    np.testing.assert_allclose(plan.reference(0.02), Q)
    np.testing.assert_allclose(plan.reference(0.12), Q + 0.05)
    rtc.commit(plan, 100.0)
    assert not rtc.due(101.451)
    assert rtc.due(101.453)


def test_old_chunks_and_envelope_rejections_do_not_reset_starvation():
    rtc = controller(execute_steps=1, starvation_timeout_s=0.1)
    plan, _ = rtc.prepare(ready(target=Q), Q, 100.0)
    rtc.commit(plan, 100.0)
    rtc.check_waiting(100.1)
    assert rtc.prepare(ready(age=2.0), Q, 100.1)[1]["status"] == "stale_rejected"
    with pytest.raises(TimeoutError, match="starvation"):
        rtc.check_waiting(100.21)
    bad = ready(target=np.full(7, 100.0))
    assert rtc.prepare(bad, Q, 100.1)[0] is None
    assert rtc.prepare(bad, Q, 100.1)[0] is None
    with pytest.raises(ValueError, match="three model chunks"):
        rtc.prepare(bad, Q, 100.1)


def test_tracking_compares_current_state_to_timed_reference():
    rtc = controller(track_hold_s=0.1)
    plan, _ = rtc.prepare(ready(target=Q), Q, 100.0)
    rtc.commit(plan, 100.0)
    rtc.check(Q + 0.3, 100.1)
    with pytest.raises(ValueError, match="trajectory"):
        rtc.check(Q + 0.3, 100.21)
    with pytest.raises(TimeoutError, match="first"):
        controller(first_chunk_timeout_s=0.1).check_waiting(100.2)
    with pytest.raises(TimeoutError, match="maximum runtime"):
        controller(max_runtime_s=0.1).check(Q, 100.2)


def test_joint_order_and_actual_latency_control_selected_head():
    rtc = controller(execute_steps=2)
    rtc._indices = list(reversed(range(7)))
    rtc._lower, rtc._upper = np.full(7, -4), np.full(7, 5)
    actions = np.tile(Q, (50, 1)) + np.arange(50)[:, None] * 0.001
    plan, _ = rtc.prepare((actions, {"inference_id": "x"}, 99.69), Q[::-1], 100.0)
    assert plan.metadata["drop_steps"] == 7
    np.testing.assert_allclose(plan.positions[-1], (Q + 0.008)[::-1])


def aligned_ready(actions, *, state_age=0.65, image_lag=0.11):
    state_stamp = 100.0 - state_age
    return (
        actions,
        {
            "inference_id": "aligned",
            "source_state_time_s": state_stamp,
            "source_image_times_s": {
                "cam0": state_stamp - image_lag,
                "cam1": state_stamp,
            },
        },
        state_stamp - image_lag,
    )


def test_aligned_grid_consumes_full_age_and_keeps_future_model_timestamps():
    rtc = controller(align_source_time=True)
    source_times = np.arange(1, 51) * 0.05
    actions = Q + source_times[:, None] * 0.1
    current = Q + 0.65 * 0.1
    plan, rejection = rtc.prepare(aligned_ready(actions), current, 100.0)
    assert rejection is None
    assert plan.metadata["drop_steps"] == 13
    assert plan.metadata["action_age_s"] == pytest.approx(0.65)
    np.testing.assert_allclose(np.diff(plan.times[1:]), 0.05)
    np.testing.assert_allclose(
        plan.positions[3:], Q + (0.65 + plan.times[3:, None]) * 0.1
    )
    assert 0.65 + plan.times[-1] <= 2.5


def test_bridge_joins_active_reference_without_shifting_tail_or_exceeding_speed():
    rtc = controller(align_source_time=True)
    initial, _ = rtc.prepare(aligned_ready(np.tile(Q, (50, 1))), Q, 100.0)
    rtc.commit(initial, 99.8)
    targets = np.tile(Q + 0.04, (50, 1))
    plan, rejection = rtc.prepare(aligned_ready(targets), Q + 0.002, 100.0)
    assert rejection is None
    assert plan.metadata["bridge_steps"] == 3
    np.testing.assert_allclose(plan.positions[0], Q)
    np.testing.assert_allclose(plan.velocities[0], 0.0)
    np.testing.assert_allclose(
        plan.positions[4:], np.tile(Q + 0.04, (len(plan.positions) - 4, 1))
    )
    assert np.max(plan.peaks()[0]) <= 0.5 + 1e-9
    np.testing.assert_allclose(plan.velocities[4:], 0.0, atol=1e-12)
    assert plan.duration_s == pytest.approx(1.82)


@pytest.mark.parametrize(
    "failure", ["handoff", "tail", "bridge", "remaining", "future"]
)
def test_alignment_rejects_unsafe_chunks_and_preserves_active_plan(failure):
    rtc = controller(align_source_time=True, max_chunk_age_s=3)
    initial, _ = rtc.prepare(aligned_ready(np.tile(Q, (50, 1))), Q, 100.0)
    rtc.commit(initial, 99.8)
    current = Q.copy()
    actions = np.tile(Q, (50, 1))
    age = 0.65
    if failure == "handoff":
        current += 0.3
    if failure == "tail":
        actions[30:, 0] += 0.2
    if failure == "bridge":
        actions[:, 0] += 0.2
    if failure == "remaining":
        age = 2.35
    if failure == "future":
        age = -0.05
    plan, rejection = rtc.prepare(aligned_ready(actions, state_age=age), current, 100.0)
    assert plan is None and rejection["status"].endswith("rejected")
    assert rtc.active is initial and rtc.sent_at == 100.0
    rtc.check_waiting(102)
    with pytest.raises(TimeoutError, match="starvation"):
        rtc.check_waiting(104.1)


@pytest.mark.parametrize("lag", [0.011, 0.018, -0.018])
def test_small_tracking_error_preserves_commanded_path_without_feedback_rebase(lag):
    rtc = controller(align_source_time=True)
    initial, _ = rtc.prepare(aligned_ready(np.tile(Q, (50, 1))), Q, 100.0)
    rtc.commit(initial, 99.8)
    current = Q.copy()
    current[6] -= lag
    actions = np.tile(Q + 0.04, (50, 1))
    plan, rejection = rtc.prepare(aligned_ready(actions), current, 100.0)
    assert rejection is None
    assert plan.metadata["handoff_anchor"] == "previous_reference"
    np.testing.assert_allclose(plan.positions[0], Q)
    assert plan.metadata["tracking_error_rad"][6] == pytest.approx(abs(lag))
    assert np.max(plan.peaks()[0]) <= 0.5 + 1e-9
    assert rtc.active is initial


@pytest.mark.parametrize("lag", [0.04, 0.0493, 0.0727])
def test_continuous_handoff_allows_tracking_lag_larger_than_one_command_step(lag):
    rtc = controller(align_source_time=True, lead_time_s=0.05)
    initial, rejection = rtc.prepare(aligned_ready(np.tile(Q, (50, 1))), Q, 100.0)
    assert rejection is None
    rtc.commit(initial, 100.0)
    current = Q.copy()
    current[6] -= lag
    rtc.check(current, 100.25)
    plan, rejection = rtc.prepare(
        aligned_ready(np.tile(Q + 0.01, (50, 1)), state_age=0.08), current, 100.25
    )
    assert rejection is None
    assert plan.start_at_s == 100.25
    assert plan.metadata["handoff_anchor"] == "previous_reference"
    assert plan.metadata["tracking_error_rad"][6] == pytest.approx(lag)
    for elapsed in (0.0, 0.02, 0.05):
        np.testing.assert_allclose(plan.reference(elapsed), Q)
        np.testing.assert_allclose(plan.velocity(elapsed), 0.0, atol=1e-9)
    assert np.max(plan.peaks()[0]) <= 0.5 + 1e-9


@pytest.mark.parametrize("max_step", [0.025, 0.05])
def test_velocity_projection_bounds_jitter_without_retiming_or_mutating_input(max_step):
    rtc = controller(align_source_time=True, max_step=max_step)
    actions = np.tile(Q, (50, 1))
    actions[10:, 1] += np.tile([0, 0, 1.6 * max_step, 1.6 * max_step], 10)
    original = actions.copy()
    plan, rejection = rtc.prepare(aligned_ready(actions, state_age=0.08), Q, 100.0)
    assert rejection is None
    assert plan.metadata["velocity_projected"]
    assert plan.metadata["max_velocity_correction_rad"] <= 0.05
    assert plan.metadata["requested_peak_velocity_rad_s"][1] > max_step * 20
    np.testing.assert_array_equal(actions, original)
    np.testing.assert_allclose(np.diff(plan.times[1:]), 0.05)
    assert plan.duration_s == pytest.approx(2.42)
    assert np.max(np.abs(np.diff(plan.positions, axis=0))) <= max_step + 1e-9
    np.testing.assert_allclose(plan.positions[:, 0], Q[0])
    for t in np.arange(0.02, plan.duration_s - 0.05, 0.013):
        assert (
            np.max(abs(plan.reference(t + 0.05) - plan.reference(t))) <= max_step + 1e-9
        )
    rtc.commit(plan, 100)
    rtc.check_waiting(101.5)
    next_plan, rejection = rtc.prepare(
        aligned_ready(actions, state_age=0.08), plan.reference(0.22), 100
    )
    assert rejection is None
    rtc.commit(next_plan, 101.5)
    rtc.check_waiting(101.6)


def test_projection_rejects_accumulated_drift_and_reports_required_correction():
    rtc = controller(align_source_time=True)
    actions = np.tile(Q, (50, 1))
    actions[10:20, 1] += np.arange(10) * 0.04
    actions[20:, 1] += 0.36
    plan, rejection = rtc.prepare(aligned_ready(actions, state_age=0.08), Q, 100)
    assert plan is None
    assert rejection["status"] == "velocity_correction_rejected"
    assert rejection["max_velocity_correction_rad"] > 0.05
    assert rejection["velocity_correction_limit_rad"] == 0.05
    assert rtc.active is None


def test_velocity_uses_same_lead_time_and_cubic_as_position_reference():
    from lia_policies.pi05_single_franka.rtc import TimedPlan

    plan = TimedPlan(
        np.array([0.0, 0.1, 0.2]),
        np.array([Q, Q + 0.01, Q + 0.01]),
        0.05,
        {},
        np.zeros((3, 7)),
    )
    np.testing.assert_allclose(plan.velocity(0.04), 0.0)
    np.testing.assert_allclose(plan.velocity(0.10), 0.15)
    np.testing.assert_allclose(plan.velocity(0.21), 0.0, atol=1e-10)
    for t in np.arange(0.051, 0.249, 0.007):
        derivative = (plan.reference(t + 1e-6) - plan.reference(t - 1e-6)) / 2e-6
        np.testing.assert_allclose(plan.velocity(t), derivative, atol=1e-8)


@pytest.mark.parametrize("handoff_time", [0.273, 0.299, 0.32, 2.9])
def test_replacement_preserves_old_curve_through_transport_delay_and_joins_c1(
    handoff_time,
):
    rtc = controller(align_source_time=True, lead_time_s=0.05, handoff_blend_steps=4)
    actions = Q + np.arange(1, 51)[:, None] * 0.004
    initial, rejection = rtc.prepare(aligned_ready(actions, state_age=0.08), Q, 100.0)
    assert rejection is None
    rtc.commit(initial, 100.009)
    assert rtc.sent_at == 100.0
    now = 100 + handoff_time
    current = initial.reference(handoff_time)
    anchor = initial.reference(handoff_time + 0.05)
    receipt = {
        "inference_id": "next",
        "source_state_time_s": now - 0.1,
        "source_image_times_s": {"cam0": now - 0.1},
    }
    plan, rejection = rtc.prepare(
        (np.tile(anchor + 0.03, (50, 1)), receipt, now - 0.1), current - 0.005, now
    )
    assert rejection is None
    assert plan.start_at_s == now
    for t in np.linspace(0, 0.05, 51):
        np.testing.assert_allclose(
            plan.reference(t), initial.reference(handoff_time + t), atol=1e-10
        )
        np.testing.assert_allclose(
            plan.velocity(t), initial.velocity(handoff_time + t), atol=1e-10
        )
    for t in (0.05, 0.05 + plan.metadata["bridge_seconds"]):
        np.testing.assert_allclose(
            plan.velocity(t - 1e-8), plan.velocity(t + 1e-8), atol=1e-6
        )
    np.testing.assert_allclose(plan.velocities[-1], 0.0)
    assert plan.times[-1] + 0.1 <= 2.5 + 1e-9
    assert np.max(plan.peaks()[0]) <= 0.5 + 1e-9


def test_speed_check_detects_peak_between_knots_and_projection_bounds_it():
    from lia_policies.pi05_single_franka.rtc import TimedPlan

    unsafe = TimedPlan(
        np.array([0.0, 0.05]), np.array([Q, Q + 0.05]), 0.0, {}, np.zeros((2, 7))
    )
    np.testing.assert_allclose(unsafe.peaks()[0], 1.5)
    rtc = controller(align_source_time=True, max_step=0.05)
    actions = np.tile(Q, (50, 1))
    actions[12:18, 1] += 0.08
    plan, rejection = rtc.prepare(aligned_ready(actions, state_age=0.08), Q, 100)
    assert rejection is None
    assert plan.metadata["velocity_projected"]
    assert plan.peaks()[0].max() <= 1 + 1e-9
    dense_speed = np.array(
        [plan.velocity(t) for t in np.linspace(0, plan.duration_s, 5000)]
    )
    assert abs(dense_speed).max() <= 1 + 1e-9


@pytest.mark.parametrize("state_age", [0.08, 0.35, 0.65])
def test_fifty_step_prediction_executes_sixteen_source_aligned_steps(state_age):
    rtc = controller(
        align_source_time=True, execute_steps=16, min_keep_steps=8, lead_time_s=0.05
    )
    source_times = np.arange(1, 51) * 0.05
    actions = Q + source_times[:, None] * 0.03
    original = actions.copy()
    plan, rejection = rtc.prepare(
        aligned_ready(actions, state_age=state_age), Q + state_age * 0.03, 100.0
    )
    assert rejection is None
    assert plan.metadata["execute_steps"] == 16
    end = plan.metadata["model_window_end_s"]
    assert end == pytest.approx(0.85)
    assert plan.duration_s == pytest.approx(0.95)
    assert state_age + end <= 2.5
    np.testing.assert_allclose(np.diff(plan.times[1:-1]), 0.05)
    np.testing.assert_allclose(plan.reference(end), Q + (state_age + 0.85) * 0.03)
    np.testing.assert_allclose(plan.velocity(end), 0.03)
    np.testing.assert_allclose(plan.velocities[-1], 0.0)
    np.testing.assert_array_equal(actions, original)
    assert np.max(plan.peaks()[0]) <= 0.5 + 1e-9


def test_policy_version_follows_chunk_into_executed_reference_metadata():
    rtc = controller(execute_steps=8)
    actions, receipt, sampled = ready(target=Q)
    receipt["rtc_guidance"] = dict(policy_version=7, policy_run_id="run")
    plan, rejection = rtc.prepare((actions, receipt, sampled), Q, 100.0)
    assert rejection is None
    assert plan.metadata["policy_version"] == 7
    assert plan.metadata["policy_run_id"] == "run"


def rolling_plan():
    rtc = controller(
        align_source_time=True,
        execute_steps=8,
        min_keep_steps=8,
        handoff_blend_steps=4,
        refill_ratio=0.8,
        lead_time_s=0.05,
    )
    actions = Q + np.arange(1, 51)[:, None] * 0.05 * 0.05
    plan, rejection = rtc.prepare(
        aligned_ready(actions, state_age=0.08), Q + 0.08 * 0.05, 100.0
    )
    assert rejection is None
    return rtc, plan


def test_rolling_window_refills_before_its_braking_guard():
    rtc, plan = rolling_plan()
    rtc.commit(plan, 100.01)
    assert plan.metadata["model_window_end_s"] == pytest.approx(0.45)
    assert plan.refill_after_s == pytest.approx(0.32)
    assert rtc.refill_at_s == pytest.approx(100.32)
    assert not rtc.due(100.319)
    assert rtc.due(100.321)
    handoff = np.ceil(plan.refill_after_s / 0.05) * 0.05
    assert handoff + rtc.config.lead_time_s < plan.metadata["model_window_end_s"]


def test_rolling_endpoint_keeps_model_speed_and_missing_chunk_brakes_to_rest():
    _, plan = rolling_plan()
    end = plan.metadata["model_window_end_s"]
    np.testing.assert_allclose(plan.velocity(end), 0.05, atol=1e-9)
    assert plan.duration_s == pytest.approx(end + 0.2)
    samples = np.linspace(end, plan.duration_s - 1e-8, 100)
    speed = np.array([plan.velocity(t) for t in samples])
    assert np.all(np.diff(speed, axis=0) <= 1e-9)
    assert np.all(speed >= -1e-9)
    np.testing.assert_allclose(plan.positions[-1] - plan.reference(end), 0.005)
    np.testing.assert_allclose(plan.velocities[-1], 0.0)
    np.testing.assert_allclose(plan.velocity(plan.duration_s + 1), 0.0)
    np.testing.assert_allclose(plan.reference(plan.duration_s + 1), plan.positions[-1])
    assert plan.peaks()[0].max() <= 0.5 + 1e-9


def test_rolling_replacement_preserves_a_moving_overlap_without_forced_stop():
    rtc, initial = rolling_plan()
    rtc.commit(initial, 100.0)
    now = 100.35
    stamp = now - 0.08
    actions = Q + (0.08 + stamp - 100 + np.arange(1, 51)[:, None] * 0.05) * 0.05
    receipt = dict(
        inference_id="next",
        source_state_time_s=stamp,
        source_image_times_s={"cam0": stamp},
    )
    plan, rejection = rtc.prepare(
        (actions, receipt, stamp), initial.reference(now - 100), now
    )
    assert rejection is None
    assert abs(plan.velocity(0.05)).max() > 0.001
    for t in np.linspace(0, 0.05, 101):
        np.testing.assert_allclose(plan.reference(t), initial.reference(0.35 + t))
        np.testing.assert_allclose(plan.velocity(t), initial.velocity(0.35 + t))
    assert plan.peaks()[0].max() <= 0.5 + 1e-9


def test_rolling_brake_keeps_device_bounds_when_model_endpoint_nears_limit():
    rtc = controller(
        align_source_time=True,
        execute_steps=8,
        min_keep_steps=8,
        handoff_blend_steps=4,
        lead_time_s=0.05,
    )
    rtc._upper = Q + 0.048
    actions = Q + np.arange(1, 51)[:, None] * 0.05 * 0.09
    plan, rejection = rtc.prepare(
        aligned_ready(actions, state_age=0.08), Q + 0.08 * 0.09, 100.0
    )
    assert rejection is None
    low, high = plan.position_envelope()
    assert np.all(low >= rtc._lower)
    assert np.all(high <= rtc._upper + 1e-12)
    assert plan.peaks()[0].max() <= 0.5 + 1e-9
    np.testing.assert_allclose(plan.velocities[-1], 0.0)


def test_exhausted_model_horizon_stops_without_inventing_a_terminal_velocity():
    rtc = controller(
        align_source_time=True,
        execute_steps=8,
        min_keep_steps=8,
        lead_time_s=0.05,
        max_chunk_age_s=3.0,
    )
    actions = Q + np.arange(1, 51)[:, None] * 0.05 * 0.01
    plan, rejection = rtc.prepare(
        aligned_ready(actions, state_age=2.02, image_lag=0.0), Q + 0.02, 100.0
    )
    assert rejection is None
    assert plan.metadata["fallback_brake_s"] == 0
    assert plan.refill_after_s is None
    assert plan.duration_s == plan.metadata["model_window_end_s"]
    np.testing.assert_allclose(plan.velocities[-1], 0.0)


def test_adaptive_bridge_uses_a_reachable_future_point_with_fixed_execution_window():
    from scipy.interpolate import CubicHermiteSpline

    rtc, _ = rolling_plan()
    actions = np.tile(Q, (50, 1))
    actions[:, 6] += 0.28
    original = actions.copy()
    plan, rejection = rtc.prepare(aligned_ready(actions, state_age=0.08), Q, 100.0)
    assert rejection is None and plan.metadata["adaptive_bridge"]
    assert plan.metadata["bridge_steps"] > 8
    assert plan.metadata["execute_steps"] == 8
    assert plan.refill_after_s == pytest.approx(0.32)
    assert plan.duration_s == pytest.approx(0.65)
    assert plan.metadata["bridge_goal_source_time_s"] <= 2.5
    connection = CubicHermiteSpline(
        [0.0, plan.metadata["bridge_seconds"]],
        [Q, plan.metadata["bridge_goal_position_rad"]],
        [np.zeros(7), plan.metadata["bridge_goal_velocity_rad_s"]],
    )
    for t in np.linspace(0, 0.4, 61):
        np.testing.assert_allclose(plan.reference(0.05 + t), connection(t))
        np.testing.assert_allclose(plan.velocity(0.05 + t), connection(t, 1))
    np.testing.assert_array_equal(actions, original)
    assert plan.peaks()[0].max() <= 0.5 + 1e-9
    np.testing.assert_allclose(plan.velocities[-1], 0.0)
    np.testing.assert_allclose(plan.reference(10), plan.positions[-1])


def test_adaptive_bridge_preserves_moving_overlap_with_measured_tracking_lag():
    rtc, initial = rolling_plan()
    rtc.commit(initial, 100.0)
    now = 100.35
    state_stamp = now - 0.08
    actions = np.tile(initial.reference(now - 100), (50, 1))
    actions[:, 6] += 0.3
    current = initial.reference(now - 100).copy()
    current[6] -= 0.0127
    receipt = dict(
        inference_id="moving-adaptive",
        source_state_time_s=state_stamp,
        source_image_times_s={"cam0": state_stamp},
    )
    plan, rejection = rtc.prepare((actions, receipt, state_stamp), current, now)
    assert rejection is None and plan.metadata["adaptive_bridge"]
    assert plan.metadata["handoff_anchor"] == "previous_reference"
    assert plan.metadata["tracking_error_rad"][6] == pytest.approx(0.0127)
    for t in np.linspace(0.0, 0.05, 41):
        np.testing.assert_allclose(plan.reference(t), initial.reference(0.35 + t))
        np.testing.assert_allclose(plan.velocity(t), initial.velocity(0.35 + t))
    assert plan.peaks()[0].max() <= 0.5 + 1e-9
    assert rtc.active is initial


def test_adaptive_bridge_rejects_when_remaining_forecast_is_not_reachable():
    rtc = controller(
        align_source_time=True,
        execute_steps=8,
        min_keep_steps=8,
        lead_time_s=0.05,
        max_chunk_age_s=3.0,
    )
    actions = np.tile(Q, (50, 1))
    actions[:, 6] += 0.8
    plan, rejection = rtc.prepare(
        aligned_ready(actions, state_age=1.9, image_lag=0.0), Q, 100.0
    )
    assert plan is None and rejection["status"] == "velocity_alignment_rejected"
    assert rejection["bridge_seconds"] > 8 / rtc.config.control_hz
    assert rejection["required_peak_velocity_rad_s"] > 0.5
    assert rtc.active is None


def test_adaptive_bridge_cannot_bypass_tracking_or_stale_input_checks():
    rtc, initial = rolling_plan()
    rtc.commit(initial, 100.0)
    actions = np.tile(Q + 0.2, (50, 1))
    plan, rejection = rtc.prepare(
        aligned_ready(actions, state_age=0.08), Q + 0.4, 100.35
    )
    assert plan is None and rejection["status"] == "handoff_unreachable_rejected"
    plan, rejection = rtc.prepare(aligned_ready(actions, state_age=3.0), Q, 100.35)
    assert plan is None and rejection["status"] == "stale_rejected"
    assert rtc.active is initial


def test_prefix_receipt_must_match_active_reference_and_cover_handoff_time():
    rtc, initial = rolling_plan()
    rtc.commit(initial, 100.0)
    actions = np.tile(initial.reference(0.35), (50, 1))
    receipt = dict(
        inference_id="next",
        source_state_time_s=100.27,
        source_image_times_s={"cam0": 100.27},
    )
    data = actions, receipt, 100.27
    receipt["rtc_prefix"] = dict(
        conditioned=True, prefix_length=8, source_inference_id="obsolete"
    )
    assert (
        rtc.prepare(data, initial.reference(0.35), 100.35)[1]["status"]
        == "rtc_prefix_reference_stale_rejected"
    )
    receipt["rtc_prefix"]["source_inference_id"] = initial.metadata["inference_id"]
    receipt["rtc_prefix"]["prefix_length"] = 1
    assert (
        rtc.prepare(data, initial.reference(0.35), 100.35)[1]["status"]
        == "rtc_prefix_coverage_rejected"
    )
    receipt["rtc_prefix"]["prefix_length"] = 8
    plan, rejection = rtc.prepare(data, initial.reference(0.35), 100.35)
    assert rejection is None and plan.metadata["rtc_prefix_length"] == 8
    assert rtc.active is initial

import pytest

from lia_sim.validate_g20_hands import (
    bounded_target,
    hand_controls,
    verify_coverage,
    verify_motion,
)


@pytest.mark.parametrize(
    "current,target", [(0, 20), (235, 255), (245, 225), (255, 235)]
)
def test_public_count_targets_remain_integral_and_bounded(current, target):
    result = bounded_target(current, 0.0, 255.0, "count")
    assert type(result) is int and result == target


@pytest.mark.parametrize("current", [1.5, -1.0, 256.0, float("nan"), float("inf")])
def test_invalid_native_public_count_is_not_clipped(current):
    with pytest.raises(ValueError):
        bounded_target(current, 0.0, 255.0, "count")


def test_rad_target_uses_real_limits_and_rejects_unknown_units():
    assert bounded_target(0.98, 0.0, 1.0, "rad") == pytest.approx(0.83)
    with pytest.raises(ValueError):
        bounded_target(0.1, 0.0, 0.1, "rad")
    with pytest.raises(ValueError):
        bounded_target(0.1, 0.0, 1.0, "Nm")


@pytest.mark.parametrize(
    "before_ns,after_ns,before,after,target",
    [
        (0, 2, 0.0, 0.2, 0.2),
        (1, 1, 0.0, 0.2, 0.2),
        (2, 1, 0.0, 0.2, 0.2),
        (1, 2, 0.0, -0.2, 0.2),
        (1, 2, 0.0, 0.01, 0.2),
        (1, 2, 0.0, 0.2, 0.0),
        (1, 2, 0.0, float("nan"), 0.2),
    ],
)
def test_wrong_or_stale_native_feedback_fails(
    before_ns, after_ns, before, after, target
):
    with pytest.raises(ValueError):
        verify_motion(before_ns, after_ns, before, after, target)


def test_native_motion_preserves_actual_error():
    result = verify_motion(1, 2, 0.01, 0.205, 0.22)
    assert result["native_delta_rad"] == pytest.approx(0.195)
    assert result["native_error_rad"] == pytest.approx(0.015)


def test_two_representative_controls_cannot_pass_complete_fixed_coverage():
    groups = hand_controls()
    records = [
        {"group": group, "joint": joint, "status": "reached", "unit": unit}
        for group, (names, unit) in groups.items()
        for joint in names
    ]
    assert len(records) == 38
    coverage = verify_coverage(records, groups)
    assert len(coverage["left_hand"]) == 22 and len(coverage["right_hand"]) == 16
    with pytest.raises(ValueError):
        verify_coverage([records[0], records[-1]], groups)
    with pytest.raises(ValueError):
        verify_coverage(records[:-1] + [records[0]], groups)
    invalid = [dict(row) for row in records]
    invalid[-1]["unit"] = "rad"
    with pytest.raises(ValueError):
        verify_coverage(invalid, groups)

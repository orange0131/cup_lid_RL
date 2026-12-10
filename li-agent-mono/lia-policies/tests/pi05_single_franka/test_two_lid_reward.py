from copy import deepcopy
import base64
import json
from pathlib import Path

import numpy as np
import pytest
import cv2

from lia_policies.pi05_single_franka.jev_reward import (
    History,
    parse_decision,
    reward_contract,
)


SETTINGS = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "data/rewards/single_franka_two_lid_sharpa.jev.json"
    ).read_text()
)


def history_request():
    history = History(
        joint_names=SETTINGS["joint_names"],
        task=SETTINGS["task"],
        image_size=SETTINGS["image_size"],
        detail_roi=SETTINGS.get("detail_roi"),
    )
    images = dict.fromkeys(("cam0", "cam1"), np.zeros((400, 640, 3), np.uint8))
    for t in list(range(0, 120, 2)) + [118.5 + i / 10 for i in range(16)]:
        history.add(t, np.arange(29) / 10, images)
    return history.request(SETTINGS)


def response(phase="5", outcome="success", **milestones):
    choices = {
        "phase": phase,
        "outcome": outcome,
        **{
            "milestone_" + name: milestones.get(name, "not_reached")
            for name in SETTINGS["milestones"]
        },
    }
    return {
        "answers": {
            name: {"type": "choice", "choice": choice, "probabilities": {choice: 0.99}}
            for name, choice in choices.items()
        }
    }


PROGRESS = dict(
    large_lift="frame_0001",
    large_seated="frame_0005",
    small_lift="frame_0010",
    small_seated="frame_0045",
)


def test_full_two_minute_history_fits_budget_with_twenty_nine_measured_joints():
    request = history_request()
    assert request["state"]["task"] == SETTINGS["task"]
    assert request["state"]["joint_names"] == SETTINGS["joint_names"]
    assert request["state"]["history_early_stride_seconds"] == 2
    assert len(request["state"]["frames"]) == 76
    assert request["state"]["frames"][-1]["episode_seconds"] == 120
    assert len(request["assets"]) == 170
    assert all(
        len(frame["joint_positions"]) == 29 for frame in request["state"]["frames"]
    )
    assert len(request["assets"]) * 280 * 280 * 3 < 40 * 1024 * 1024
    assert "target_detail" in request["state"]["frames"][-1]["views"]
    assert "target_detail" not in request["state"]["frames"][0]["views"]
    asset = next(iter(request["assets"].values()))
    image = cv2.imdecode(
        np.frombuffer(base64.b64decode(asset["data_base64"]), np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert image.shape == (280, 280, 3)


def test_complete_ordered_success_has_one_reward_per_stage():
    result = parse_decision(response(**PROGRESS), SETTINGS, history_request())
    assert result["label"] == "success"
    assert [event["event_id"] for event in result["milestone_events"]] == list(PROGRESS)
    assert result["episode_return"] == pytest.approx(1.5)


def test_only_large_lid_is_partial_progress_and_not_success():
    result = parse_decision(
        response(
            phase="2",
            outcome="not_success",
            **{name: PROGRESS[name] for name in ("large_lift", "large_seated")},
        ),
        SETTINGS,
        history_request(),
    )
    assert result["label"] == "failure"
    assert result["episode_return"] == pytest.approx(-0.25)


@pytest.mark.parametrize(
    "progress",
    [
        {},
        {**PROGRESS, "small_lift": "frame_0002"},
        {**PROGRESS, "large_seated": "unknown"},
    ],
)
def test_missing_or_wrong_order_evidence_requires_review_even_if_outcome_says_success(
    progress,
):
    result = parse_decision(response(**progress), SETTINGS, history_request())
    assert result["label"] == "unknown"
    assert result["reward"] is None
    assert result["milestone_events"] == []


def test_toppling_and_drops_remain_negative_with_partial_progress():
    result = parse_decision(
        response(
            phase="1",
            outcome="cup_toppled",
            large_lift="frame_0001",
            large_drop="frame_0005",
        ),
        SETTINGS,
        history_request(),
    )
    assert result["terminal_outcome"] == "cup_toppled"
    assert result["episode_return"] == pytest.approx(-1.20)


def test_drop_without_prior_lift_is_not_invented():
    result = parse_decision(
        response(phase="0", outcome="not_success", large_drop="frame_0005"),
        SETTINGS,
        history_request(),
    )
    assert result["milestone_events"] == []
    assert result["episode_return"] == -0.5


def test_dependencies_and_task_semantics_are_part_of_resume_contract():
    original = reward_contract(SETTINGS)
    for field in (
        "task",
        "required_success_milestones",
        "joint_names",
        "scene_description",
    ):
        changed = deepcopy(SETTINGS)
        changed[field] = "different" if field == "task" else []
        assert reward_contract(changed) != original
    changed = deepcopy(SETTINGS)
    changed["milestones"]["small_lift"]["after"] = []
    assert reward_contract(changed) != original


def test_undeclared_dependency_fails_instead_of_silently_losing_reward():
    changed = deepcopy(SETTINGS)
    changed["milestones"]["large_lift"]["after"] = ["missing"]
    with pytest.raises(ValueError, match="dependencies"):
        parse_decision(response(**PROGRESS), changed, history_request())

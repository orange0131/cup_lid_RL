import base64
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from lia_policies.pi05_single_franka.jev_reward import (
    DecisionsClient,
    History,
    encode_image,
    load_key,
    parse_decision,
)

ROOT = Path(__file__).resolve().parents[3]
CURRENT_SETTINGS = json.loads(
    (ROOT / "data/rewards/single_franka_cap.jev.json").read_text()
)
LEGACY_SETTINGS = deepcopy(CURRENT_SETTINGS)
LEGACY_SETTINGS.update(
    reward_version="cap_jev_v2", minimum_probability=0.5, probability_weighted=True
)
LEGACY_SETTINGS.pop("terminal_rewards")
LEGACY_SETTINGS["milestones"].pop("drop")
SETTINGS = deepcopy(LEGACY_SETTINGS)
SETTINGS.update(minimum_probability=0.9, probability_weighted=False)
SETTINGS["milestones"].pop("empty_grasp")


def reply(phase="5", outcome="success", probability=0.99):
    return {
        "answers": {
            "phase": {
                "type": "choice",
                "choice": phase,
                "probabilities": {phase: probability},
            },
            "outcome": {
                "type": "choice",
                "choice": outcome,
                "probabilities": {outcome: probability},
            },
        }
    }


def test_long_history_has_exact_requested_times_two_real_views_and_seven_joints():
    history = History()
    images = {k: np.full((400, 640, 3), 100, np.uint8) for k in ("cam0", "cam1")}
    times = list(range(0, 20, 2)) + [18.5 + i / 10 for i in range(16)]
    for t in times:
        history.add(t, np.arange(7) / 10, images)
    request = history.request(SETTINGS, at=20)
    assert len(request["state"]["frames"]) == 26
    assert len(request["assets"]) == 52
    assert len(request["state"]["joint_names"]) == 7
    assert [f["seconds_ago"] for f in request["state"]["frames"]] == [
        round(20 - t, 6) for t in times
    ]
    assert {v for f in request["state"]["frames"] for v in f["views"].values()} == set(
        request["assets"]
    )
    assert all(len(f["joint_positions"]) == 7 for f in request["state"]["frames"])
    assert all("executed_joint_target" not in f for f in request["state"]["frames"])
    asset = next(iter(request["assets"].values()))
    decoded = cv2.imdecode(
        np.frombuffer(base64.b64decode(asset["data_base64"]), np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert decoded.shape == (280, 448, 3)


def test_missing_recent_frames_and_unsynchronized_images_are_not_fabricated():
    h = History()
    images = dict.fromkeys(("cam0", "cam1"), np.zeros((280, 448, 3), np.uint8))
    h.add(0, np.zeros(7), images)
    h.add(20, np.zeros(7), images)
    with pytest.raises(ValueError, match="missing reward observation"):
        h.request(SETTINGS)
    with pytest.raises(ValueError, match="synchronized"):
        History().add(0, np.zeros(7), images, image_times={"cam0": 0, "cam1": -0.2})


def test_success_requires_both_clear_phase_and_outcome_and_allows_contact():
    assert parse_decision(reply(), SETTINGS)["reward"] == 1
    assert "允许末端继续接触" in SETTINGS["questions"]["phase"]["criteria"]["5"]
    for response in (
        reply(phase="4"),
        reply(probability=0.8),
        reply(outcome="unknown"),
        reply(outcome="not_success"),
    ):
        assert parse_decision(response, SETTINGS)["reward"] is None
    assert (
        parse_decision(reply(phase="3", outcome="not_success"), SETTINGS)["reward"] == 0
    )
    with pytest.raises(ValueError):
        parse_decision(reply(probability=float("nan")), SETTINGS)


def test_env_key_is_loaded_without_shell_execution(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("export OPENROUTER_API_KEY='test-literal-$(false)'\n")
    assert load_key(env) == "test-literal-$(false)"
    monkeypatch.setenv("OPENROUTER_API_KEY", "override")
    assert load_key(env) == "override"


def test_region_error_never_returns_a_reward_or_leaks_key(monkeypatch):
    from io import BytesIO
    from urllib.error import HTTPError
    from lia_policies.pi05_single_franka import jev_reward

    key = "secret-for-test"

    def fail(request, timeout):
        assert request.get_header("Authorization") == "Bearer " + key
        raise HTTPError(
            request.full_url,
            403,
            "Forbidden",
            {},
            BytesIO(json.dumps({"error": {"message": "Unavailable " + key}}).encode()),
        )

    monkeypatch.setattr(jev_reward, "urlopen", fail)
    with pytest.raises(RuntimeError, match="403") as error:
        DecisionsClient(key, SETTINGS).evaluate({})
    assert key not in str(error.value)


def test_access_probe_does_not_contain_robot_images(monkeypatch):
    client = DecisionsClient("unused", SETTINGS)

    def post(request):
        assert "assets" not in request
        return {"answers": {"ready": {"choice": "ok"}}}

    monkeypatch.setattr(client, "_post", post)
    client.check_access()


def milestone_request():
    h = History()
    images = {k: np.zeros((280, 448, 3), np.uint8) for k in ("cam0", "cam1")}
    for t in [0, 2, 4] + [4.5 + i / 10 for i in range(16)]:
        h.add(t, np.zeros(7), images)
    return h.request(SETTINGS, at=6)


def with_milestones(response, lift="frame_0001", at_cup="frame_0002", probability=0.99):
    for name, choice in (("lift", lift), ("at_cup", at_cup)):
        response["answers"]["milestone_" + name] = {
            "type": "choice",
            "choice": choice,
            "probabilities": {choice: probability},
        }
    return response


def test_partial_progress_does_not_require_terminal_success():
    request = milestone_request()
    result = parse_decision(
        with_milestones(reply(phase="3", outcome="not_success")), SETTINGS, request
    )
    assert result["label"] == "failure" and result["reward"] == 0
    assert result["episode_return"] == pytest.approx(0.3)
    assert [
        (e["event_id"], e["episode_seconds"], e["reward"])
        for e in result["milestone_events"]
    ] == [("lift", 2, 0.1), ("at_cup", 4, 0.2)]
    assert parse_decision(with_milestones(reply()), SETTINGS, request)[
        "episode_return"
    ] == pytest.approx(1.3)


@pytest.mark.parametrize(
    "lift,at_cup,probability",
    [
        ("unknown", "frame_0002", 0.99),
        ("frame_0000", "frame_0002", 0.99),
        ("frame_0001", "frame_0002", 0.8),
    ],
)
def test_uncertain_or_initial_state_never_earns_milestones(lift, at_cup, probability):
    result = parse_decision(
        with_milestones(reply(), lift, at_cup, probability),
        SETTINGS,
        milestone_request(),
    )
    assert result["milestone_events"] == []
    assert result["episode_return"] == 1


def test_cup_before_lift_is_not_rewarded_and_unknown_terminal_discards_episode():
    request = milestone_request()
    result = parse_decision(
        with_milestones(reply(), "frame_0002", "frame_0001"), SETTINGS, request
    )
    assert [e["event_id"] for e in result["milestone_events"]] == ["lift"]
    result = parse_decision(
        with_milestones(reply(outcome="unknown")), SETTINGS, request
    )
    assert result["milestone_events"] == [] and result["episode_return"] is None


def test_hallucinated_frame_reference_is_rejected():
    with pytest.raises(ValueError, match="milestone_lift"):
        parse_decision(
            with_milestones(reply(), lift="frame_9999"), SETTINGS, milestone_request()
        )


def test_uncertain_first_frame_uses_conservative_cumulative_confirmation_time():
    response = with_milestones(reply(), at_cup="not_reached")
    response["answers"]["milestone_lift"]["probabilities"] = {
        "frame_0001": 0.60,
        "frame_0002": 0.32,
        "not_reached": 0.08,
    }
    result = parse_decision(response, SETTINGS, milestone_request())
    (event,) = result["milestone_events"]
    assert event["episode_seconds"] == 4
    assert event["evidence_frame"] == "frame_0002"
    assert event["probability"] == pytest.approx(0.92)
    assert result["episode_return"] == pytest.approx(1.1)


@pytest.mark.parametrize(
    "extra", [{"frame_0002": 0.9}, {"frame_9999": 0.01}, {"unknown": float("nan")}]
)
def test_invalid_milestone_distribution_is_rejected(extra):
    response = with_milestones(reply())
    response["answers"]["milestone_lift"]["probabilities"].update(extra)
    with pytest.raises(ValueError, match="milestone_lift"):
        parse_decision(response, SETTINGS, milestone_request())


def test_sixty_second_history_keeps_start_two_second_keyframes_and_recent_motion():
    history = History()
    images = dict.fromkeys(("cam0", "cam1"), np.zeros((10, 16, 3), np.uint8))
    times = list(range(0, 60, 2)) + [58.5 + i / 10 for i in range(16)]
    for t in times:
        history.add(t, np.zeros(7), images)
    request = history.request(SETTINGS, at=60)
    frames = request["state"]["frames"]
    assert len(frames) == 46 and len(request["assets"]) == 92
    assert [f["episode_seconds"] for f in frames] == times
    assert frames[0]["seconds_ago"] == 60
    assert frames[-1]["seconds_ago"] == 0


def weighted_request_and_reply(
    *, success_probability=0.8, empty="not_reached", probability=0.8
):
    request = milestone_request()
    request["questions"]["milestone_empty_grasp"] = deepcopy(
        request["questions"]["milestone_lift"]
    )
    response = with_milestones(
        reply(probability=success_probability), probability=probability
    )
    response["answers"]["milestone_empty_grasp"] = {
        "type": "choice",
        "choice": empty,
        "probabilities": {empty: probability},
    }
    return request, response


@pytest.mark.parametrize(
    "p,label", [(0.5, "unknown"), (0.5001, "success"), (0.8, "success")]
)
def test_weighted_success_requires_strict_majority(p, label):
    result = parse_decision(reply(probability=p), LEGACY_SETTINGS)
    assert result["label"] == label
    assert result["reward"] == (None if label == "unknown" else p)


def test_weighted_empty_grasp_survives_later_success_and_is_once_only():
    request, response = weighted_request_and_reply(empty="frame_0001")
    result = parse_decision(response, LEGACY_SETTINGS, request)
    assert [e["reward"] for e in result["milestone_events"]] == pytest.approx(
        [0.08, 0.16, -0.08]
    )
    assert result["episode_return"] == pytest.approx(0.96)
    assert len({e["event_id"] for e in result["milestone_events"]}) == 3


@pytest.mark.parametrize("empty", ["unknown", "not_reached", "frame_0000"])
def test_empty_grasp_requires_positive_time_visual_evidence(empty):
    request, response = weighted_request_and_reply(empty=empty)
    result = parse_decision(response, LEGACY_SETTINGS, request)
    assert "empty_grasp" not in [e["event_id"] for e in result["milestone_events"]]


def test_event_weight_uses_total_probability_not_single_frame_or_confirmation_probability():
    request, response = weighted_request_and_reply()
    response["answers"]["milestone_lift"]["probabilities"] = {
        "frame_0001": 0.4,
        "frame_0002": 0.3,
        "unknown": 0.3,
    }
    result = parse_decision(response, LEGACY_SETTINGS, request)
    event = result["milestone_events"][0]
    assert event["episode_seconds"] == 4
    assert event["reward"] == pytest.approx(0.07)


def test_default_request_includes_explicit_empty_grasp_visual_question():
    settings = deepcopy(CURRENT_SETTINGS)
    history = History()
    images = dict.fromkeys(("cam0", "cam1"), np.zeros((10, 16, 3), np.uint8))
    for t in [i / 10 for i in range(21)]:
        history.add(t, np.zeros(7), images)
    question = history.request(settings)["questions"]["milestone_empty_grasp"]
    assert "杯盖仍清楚留在原支撑面" in question["instructions"]
    assert "unknown" in question["criteria"]


def test_empty_grasp_can_make_a_failed_episode_negative_without_positive_milestones():
    request, response = weighted_request_and_reply(empty="frame_0001")
    response["answers"].update(
        reply(phase="1", outcome="not_success", probability=0.8)["answers"]
    )
    for name in ("lift", "at_cup"):
        response["answers"]["milestone_" + name].update(
            choice="not_reached", probabilities={"not_reached": 0.9}
        )
    result = parse_decision(response, LEGACY_SETTINGS, request)
    assert result["label"] == "failure"
    assert result["episode_return"] == pytest.approx(-0.08)
    assert [e["event_id"] for e in result["milestone_events"]] == ["empty_grasp"]


def test_exact_half_probability_never_awards_positive_or_negative_events():
    request, response = weighted_request_and_reply(empty="frame_0001", probability=0.5)
    result = parse_decision(response, LEGACY_SETTINGS, request)
    assert result["milestone_events"] == []
    assert result["episode_return"] == 0.8


@pytest.mark.parametrize(
    "phase,outcome,p,label,reward,terminal_outcome",
    [
        ("5", "success", 0.8, "success", 1.0, "success"),
        ("5", "success", 0.79, "unknown", None, None),
        ("3", "not_success", 0.8, "failure", -0.5, "failure"),
        ("unknown", "cup_toppled", 0.8, "failure", -1.0, "cup_toppled"),
        ("unknown", "cup_toppled", 0.79, "unknown", None, None),
        ("unknown", "unknown", 0.99, "unknown", None, None),
        ("5", "not_success", 0.99, "unknown", None, None),
    ],
)
def test_v3_fixed_terminal_rewards_require_evidence(
    phase, outcome, p, label, reward, terminal_outcome
):
    result = parse_decision(reply(phase, outcome, p), CURRENT_SETTINGS)
    assert (result["label"], result["reward"], result["terminal_outcome"]) == (
        label,
        reward,
        terminal_outcome,
    )


def v3_episode(*, phase="3", outcome="not_success", **choices):
    request = milestone_request()
    for name in CURRENT_SETTINGS["milestones"]:
        request["questions"]["milestone_" + name] = deepcopy(
            request["questions"]["milestone_lift"]
        )
    response = reply(phase, outcome)
    for name in CURRENT_SETTINGS["milestones"]:
        choice = choices.get(name, "not_reached")
        response["answers"]["milestone_" + name] = {
            "type": "choice",
            "choice": choice,
            "probabilities": {choice: 0.8},
        }
    return parse_decision(response, CURRENT_SETTINGS, request)


def test_v3_full_partial_progress_still_has_negative_failed_return():
    result = v3_episode(lift="frame_0001", at_cup="frame_0002")
    assert result["episode_return"] == pytest.approx(-0.2)
    assert [e["reward"] for e in result["milestone_events"]] == [0.1, 0.2]


def test_v3_drop_and_empty_grasp_remain_penalized_after_successful_retry():
    result = v3_episode(
        phase="5",
        outcome="success",
        lift="frame_0002",
        at_cup="frame_0003",
        drop="frame_0004",
        empty_grasp="frame_0001",
    )
    assert result["episode_return"] == pytest.approx(0.9)
    assert len({e["event_id"] for e in result["milestone_events"]}) == 4
    assert [e["reward"] for e in result["milestone_events"]] == [0.1, 0.2, -0.1, -0.3]


@pytest.mark.parametrize(
    "lift,drop",
    [
        ("not_reached", "frame_0002"),
        ("frame_0002", "frame_0001"),
        ("frame_0001", "frame_0001"),
        ("frame_0001", "unknown"),
    ],
)
def test_v3_drop_requires_a_confirmed_earlier_lift(lift, drop):
    result = v3_episode(lift=lift, drop=drop)
    assert "drop" not in [e["event_id"] for e in result["milestone_events"]]


def test_v3_toppling_replaces_failure_penalty_and_unknown_discards_events():
    result = v3_episode(outcome="cup_toppled", lift="frame_0001", at_cup="frame_0002")
    assert result["episode_return"] == pytest.approx(-0.7)
    result = v3_episode(outcome="unknown", lift="frame_0001", drop="frame_0002")
    assert result["episode_return"] is None and result["milestone_events"] == []

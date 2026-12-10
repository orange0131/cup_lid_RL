import json
from pathlib import Path
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from lia_workbench.experiments.expo_jev_reward import JevEpisodeReward


def test_extension_uses_original_episode_clock_and_keeps_capture_errors(
    tmp_path, monkeypatch
):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    judge = JevEpisodeReward(
        None,
        NS(settings={"episode_seconds": 20}),
        directory=tmp_path,
        log=lambda _: None,
    )
    judge.started, judge.episode_seconds, judge.error = 100, 20, None
    clock[0] = 119.9
    assert not judge.ready()
    judge.extend_episode(60)
    clock[0] = 120
    assert not judge.ready()
    clock[0] = 159.99
    assert not judge.ready()
    clock[0] = 160
    assert judge.ready() and judge.started == 100
    with pytest.raises(ValueError, match="at most 60"):
        judge.extend_episode(61)
    judge.error = RuntimeError("camera lost")
    with pytest.raises(RuntimeError, match="capture failed"):
        judge.ready()


def test_sharpa_assisted_duration_is_bounded_by_its_two_minute_contract(tmp_path):
    judge = JevEpisodeReward(
        None,
        NS(settings={"episode_seconds": 60, "max_episode_seconds": 120}),
        directory=tmp_path,
        log=lambda _: None,
    )
    judge.episode_seconds = 60
    judge.extend_episode(120)
    assert judge.episode_seconds == 120
    with pytest.raises(ValueError, match="at most 120"):
        judge.extend_episode(121)


def test_unknown_decision_is_saved_and_raised_as_a_distinct_outcome(tmp_path):
    from lia_workbench.experiments.expo_jev_reward import UnknownRewardOutcome

    logs = []
    decision = {"label": "unknown", "reward": None, "milestone_events": []}
    client = NS(settings={}, evaluate=lambda _: (decision, {"answers": {}}))
    judge = JevEpisodeReward(None, client, directory=tmp_path, log=logs.append)
    judge.error = None
    judge.history = NS(
        request=lambda _: {"state": {"frames": []}}, frames=[NS(elapsed=20)]
    )
    judge._capture = lambda: None
    with pytest.raises(UnknownRewardOutcome):
        judge.finish()
    assert (
        json.loads((tmp_path / "episode-0000.decision.json").read_text())["reward"]
        is None
    )
    assert logs[0]["decision"]["label"] == "unknown"


@pytest.mark.parametrize("camera_delays", [(0, 0), (0.135, 0.042), (0.185, 0.03)])
def test_history_samples_independently_and_request_freezes_before_evaluation(
    tmp_path, camera_delays
):
    settings = json.loads(Path("data/rewards/single_franka_cap.jev.json").read_text())
    settings["episode_seconds"] = 1.6
    seen, logs = [], []

    class Body:
        clock = NS(now_ns=lambda: time.monotonic_ns())

        def get_observation(self):
            stamp = time.monotonic()
            return NS(
                state_time=stamp,
                image_times={
                    k: stamp - delay
                    for k, delay in zip(("cam0", "cam1"), camera_delays)
                },
                state={"joint_pos": np.zeros(7)},
                images={k: np.zeros((280, 448, 3), np.uint8) for k in ("cam0", "cam1")},
            )

    class Client:
        def evaluate(self, request):
            assert judge.thread is None
            seen.append(request)
            return {"label": "success", "reward": 1.0}, {"answers": {}}

    client = Client()
    client.settings = settings
    judge = JevEpisodeReward(Body(), client, directory=tmp_path, log=logs.append)
    try:
        judge.start()
        while not judge.ready():
            time.sleep(0.05)
        assert judge.finish() == "success"
        assert len(seen[0]["state"]["frames"]) == 16
        assert len(seen[0]["assets"]) == 32
        for frame in judge.history.frames:
            stamps = [frame.elapsed, *frame.image_times.values()]
            assert max(stamps) - min(stamps) <= 0.1
        assert logs[0]["observed_through_seconds"] >= 1.5
        assert (tmp_path / "episode-0001.request.json").exists()
        assert (tmp_path / "episode-0001.decision.json").exists()
    finally:
        judge.close()


def test_alignment_preserves_measured_states_and_original_image_times(tmp_path):
    from collections import deque
    import base64
    import cv2
    from lia_policies.pi05_single_franka.jev_reward import History

    now = [100.0]

    class Body:
        clock = NS(now_ns=lambda: round(now[0] * 1e9))

        def get_observation(self):
            stamps = {"cam0": now[0] - 0.14, "cam1": now[0] - 0.04}
            return NS(
                state_time=now[0],
                image_times=stamps,
                state={"joint_pos": np.full(7, now[0] - 100)},
                images={
                    k: np.full((280, 448, 3), round((stamp - 99) * 100), np.uint8)
                    for k, stamp in stamps.items()
                },
            )

    judge = JevEpisodeReward(Body(), None, directory=tmp_path, log=lambda _: None)
    judge.samples, judge.history, judge.origin = deque(maxlen=32), History(), None
    for i in range(16):
        now[0] = 100 + i * 0.05
        judge._capture()
    assert len(judge.history.frames) >= 5
    for frame in judge.history.frames:
        state_stamp = judge.origin + frame.elapsed
        assert frame.joints == pytest.approx([state_stamp - 100] * 7)
        assert state_stamp < now[0]
        for k, stamp in frame.image_times.items():
            source_stamp = judge.origin + stamp
            assert abs(source_stamp - state_stamp) < 0.03
            image = cv2.imdecode(
                np.frombuffer(
                    base64.b64decode(frame.assets[k]["data_base64"]), np.uint8
                ),
                cv2.IMREAD_COLOR,
            )
            assert image[0, 0, 0] == round((source_stamp - 99) * 100)


def test_unmatchable_streams_fail_before_starting_reward_worker(tmp_path):
    class Body:
        clock = NS(now_ns=lambda: time.monotonic_ns())

        def get_observation(self):
            now = time.monotonic()
            return NS(
                state_time=now - 0.25,
                image_times={"cam0": now - 0.02, "cam1": now - 0.02},
                state={"joint_pos": np.zeros(7)},
                images={k: np.zeros((280, 448, 3), np.uint8) for k in ("cam0", "cam1")},
            )

    judge = JevEpisodeReward(
        Body(),
        NS(settings={"episode_seconds": 60}),
        directory=tmp_path,
        log=lambda _: None,
    )
    with pytest.raises(ValueError, match="after warmup; cam0.*offset="):
        judge.start()
    assert judge.thread is None
    assert not judge.history.frames


def test_access_failure_prevents_robot_factory(monkeypatch):
    from lia_policies.pi05_single_franka import jev_reward
    from lia_robots.robots import franka_single
    from lia_workbench.experiments import expo_rollout

    monkeypatch.setattr(expo_rollout.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(jev_reward, "load_key", lambda _: "unused-test-key")

    def rejected(self):
        raise RuntimeError("HTTP 403 region unavailable")

    def forbidden(*args, **kwargs):
        pytest.fail("must not construct a robot when the reward service is unavailable")

    monkeypatch.setattr(jev_reward.DecisionsClient, "check_access", rejected)
    monkeypatch.setattr(franka_single, "franka_single", forbidden)
    with pytest.raises(RuntimeError, match="403"):
        expo_rollout.main(["--mode", "train", "--reward", "jev"])


def review_judge(tmp_path, review, label="unknown"):
    settings = json.loads(Path("data/rewards/single_franka_cap.jev.json").read_text())
    frames = [
        dict(frame_id=f"frame_{i:04d}", episode_seconds=t)
        for i, t in enumerate([0, 0.15, 0.3, 0.45, 0.6])
    ]
    criteria = {
        **{f["frame_id"]: "evidence" for f in frames},
        "unknown": "unknown",
        "not_reached": "not reached",
    }
    request = {
        "state": {"frames": frames},
        "questions": {
            "milestone_" + k: {"criteria": criteria} for k in settings["milestones"]
        },
    }
    response = {
        "answers": {
            "milestone_" + k: {
                "type": "choice",
                "choice": f"frame_{i:04d}",
                "probabilities": {f"frame_{i:04d}": 0.95, "unknown": 0.05},
            }
            for i, k in enumerate(settings["milestones"], 1)
        }
    }
    decision = dict(
        label=label,
        phase="5",
        phase_probability=0.8,
        outcome="success",
        outcome_probability=0.72,
        reward=(1.0 if label == "success" else -0.5 if label == "failure" else None),
        terminal_outcome=label,
        milestone_events=[],
        request_id="test-request",
    )
    logs = []
    judge = JevEpisodeReward(
        None,
        NS(settings=settings, evaluate=lambda _: (decision, response)),
        directory=tmp_path,
        log=logs.append,
        review=review,
    )
    judge.error = None
    judge.history = NS(request=lambda _: request, frames=[NS(elapsed=20)])
    judge._capture = lambda: None
    return judge, logs


@pytest.mark.parametrize("label", ["success", "failure", "cup_toppled", "discard"])
def test_human_review_preserves_raw_decision_and_records_effective_reward(
    tmp_path, label
):
    from lia_workbench.experiments.expo_jev_reward import UnknownRewardOutcome

    def review(decision):
        assert decision["label"] == "unknown"
        assert (tmp_path / "episode-0000.response.json").exists()
        assert not (tmp_path / "episode-0000.resolution.json").exists()
        return label

    judge, logs = review_judge(tmp_path, review)
    if label == "discard":
        with pytest.raises(UnknownRewardOutcome):
            judge.finish()
    else:
        assert judge.finish() == ("failure" if label == "cup_toppled" else label)
        assert sum(e["reward"] for e in judge.reward_events) == pytest.approx(
            (0.1 + 0.2 - 0.1 - 0.3)
        )
    raw = json.loads((tmp_path / "episode-0000.decision.json").read_text())
    resolved = json.loads((tmp_path / "episode-0000.resolution.json").read_text())
    assert raw["label"] == "unknown" and raw["reward"] is None
    assert resolved["source"] == "human_review"
    assert resolved["label"] == ("failure" if label == "cup_toppled" else label)
    assert resolved["terminal_outcome"] == label
    assert resolved["request_id"] == "test-request"
    assert resolved["reward"] == (
        None
        if label == "discard"
        else {"success": 1.0, "failure": -0.5, "cup_toppled": -1.0}[label]
    )
    assert bool(resolved["milestone_events"]) == (label != "discard")
    assert logs[-1]["event"] == "expo_reward_resolution"


@pytest.mark.parametrize("label", ["success", "failure"])
def test_confident_jev_result_never_prompts_for_review(tmp_path, label):
    judge, _ = review_judge(
        tmp_path, lambda _: pytest.fail("automatic result must not prompt"), label
    )
    assert judge.finish() == label
    assert judge.provenance["source"] == "jev"


@pytest.mark.parametrize("predicted", ["success", "failure"])
def test_uncalibrated_visual_reward_requires_review_and_omits_unverified_events(
    tmp_path, predicted
):
    reviewed = []

    def review(decision):
        reviewed.append(decision)
        return "success"

    judge, _ = review_judge(tmp_path, review, predicted)
    judge.client.settings.update(
        review_all_outcomes=True, milestone_rewards_enabled=False
    )
    assert judge.finish() == "success"
    assert reviewed[0]["review_reason"] == "visual_calibration_incomplete"
    assert judge.terminal_reward == 1.0 and judge.reward_events == []
    assert judge.provenance["source"] == "human_review"
    raw = json.loads((tmp_path / "episode-0000.decision.json").read_text())
    assert raw["label"] == predicted


def test_api_error_never_enters_human_review(tmp_path):
    judge, _ = review_judge(
        tmp_path, lambda _: pytest.fail("API failure is not uncertain reward")
    )

    def fail(_):
        raise RuntimeError("HTTP 403")

    judge.client.evaluate = fail
    with pytest.raises(RuntimeError, match="403"):
        judge.finish()
    assert not (tmp_path / "episode-0000.resolution.json").exists()


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("1\n", "success"),
        ("2\n", "failure"),
        ("3\n", "cup_toppled"),
        ("h\n", "discard"),
        ("\n", "discard"),
        ("", "discard"),
    ],
)
def test_review_terminal_input(monkeypatch, answer, expected):
    from io import StringIO
    from lia_workbench.experiments import expo_rollout

    monkeypatch.setattr(expo_rollout.sys, "stdin", StringIO(answer))
    monkeypatch.setattr(expo_rollout.select, "select", lambda *a: ([1], [], []))
    assert expo_rollout._review_reward({}, cancelled=lambda: False) == expected


def test_review_wait_is_cancellable_without_stdin(monkeypatch):
    from io import StringIO
    from lia_workbench.experiments import expo_rollout

    monkeypatch.setattr(expo_rollout.sys, "stdin", StringIO())
    checks = iter([False, True])
    monkeypatch.setattr(expo_rollout.select, "select", lambda *a: ([], [], []))
    with pytest.raises(RuntimeError, match="review cancelled"):
        expo_rollout._review_reward({}, cancelled=lambda: next(checks))


@pytest.mark.parametrize(
    "answers,expected",
    [
        (["1\n"], "keep"),
        (["2\n", "\n"], "discard"),
        (["2\n", "h\n"], "discard_home"),
        (["bad\n", "1\n"], "keep"),
    ],
)
def test_assisted_retention_input(monkeypatch, answers, expected):
    import io
    from lia_workbench.experiments import expo_rollout

    monkeypatch.setattr(expo_rollout.sys, "stdin", io.StringIO("".join(answers)))
    monkeypatch.setattr(expo_rollout.select, "select", lambda *args: ([1], [], []))
    assert expo_rollout._review_assisted_episode(cancelled=lambda: False) == expected


def test_assisted_retention_eof_cancels(monkeypatch):
    import io
    from lia_workbench.experiments import expo_rollout

    monkeypatch.setattr(expo_rollout.sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(expo_rollout.select, "select", lambda *args: ([1], [], []))
    with pytest.raises(RuntimeError, match="cancelled"):
        expo_rollout._review_assisted_episode(cancelled=lambda: False)


def test_freezing_history_before_retention_does_not_capture_waiting_time(tmp_path):
    judge, _ = review_judge(tmp_path, None, label="success")
    captures = []
    judge._capture = lambda: captures.append(True)
    judge.freeze()
    assert judge._frozen and captures == [True]
    assert judge.finish() == "success"
    assert captures == [True]

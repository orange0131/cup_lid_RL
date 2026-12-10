from dataclasses import asdict
from types import SimpleNamespace as NS
from unittest.mock import Mock
from contextlib import nullcontext
from pathlib import Path
import ast
import logging
import threading
import time

import numpy as np
import pytest

from single_franka.motion_reward import (
    MotionReward,
    apply_motion_reward,
    bind_reward_version,
)


CFG = asdict(MotionReward())


def episode(actions, *, success=True):
    return [
        dict(
            actions=np.asarray(q, dtype=float),
            rewards=float(success and i == len(actions) - 1),
            dones=i == len(actions) - 1,
            masks=float(i != len(actions) - 1),
            is_hil=False,
            source_time=10 + i / 20,
            action_metadata=dict(
                control_source="policy",
                control_epoch=0,
                action_source="submitted_trajectory_reference",
                reference_at_monotonic_s=10 + i / 20,
            ),
        )
        for i, q in enumerate(actions)
    ]


def test_stationary_and_slow_motion_preserve_task_rewards():
    for speed in [0.0, 0.3, 0.6]:
        rows = episode(np.arange(400)[:, None] / 20 * np.full((1, 7), speed))
        result, metrics = apply_motion_reward(rows, CFG)
        assert sum(r["rewards"] for r in result) == pytest.approx(1)
        assert metrics["reward/motion_penalty"] == pytest.approx(0, abs=1e-20)
        assert all("motion_reward" not in r["action_metadata"] for r in rows)


def test_constant_high_speed_and_reversal_have_separate_costs():
    rows = episode(np.arange(20)[:, None] * np.full((1, 7), 0.05))
    result, metrics = apply_motion_reward(rows, CFG)
    assert metrics["reward/velocity_penalty"] == pytest.approx(19 * 0.03 / 400)
    assert metrics["reward/acceleration_penalty"] == 0
    rows = episode(np.tile(np.arange(20)[:, None] % 2 * 0.02, (1, 7)))
    _, metrics = apply_motion_reward(rows, CFG)
    assert metrics["reward/velocity_penalty"] == 0
    assert metrics["reward/acceleration_penalty"] > 0


@pytest.mark.parametrize("count", [400, 1200])
@pytest.mark.parametrize("success", [False, True])
def test_bounded_episode_cost_preserves_terminal_success_classification(count, success):
    rows = episode(np.tile((np.arange(count) % 2)[:, None], (1, 7)), success=success)
    result, metrics = apply_motion_reward(rows, CFG)
    assert metrics["reward/motion_penalty"] <= count / 4000 + 1e-12
    assert sum(r["rewards"] for r in result) == pytest.approx(
        float(success) - metrics["reward/motion_penalty"]
    )
    assert (result[-1]["rewards"] > 0.5) == success
    assert result[-1]["dones"] and result[-1]["masks"] == 0
    with pytest.raises(ValueError, match="already applied"):
        apply_motion_reward(result, CFG)


@pytest.mark.parametrize(
    "boundary", ["human", "hold", "ending", "acquiring", "reset_hold", "epoch", "gap"]
)
def test_takeover_reset_and_timing_boundaries_do_not_create_fake_acceleration(boundary):
    rows = episode(np.tile(np.arange(8)[:, None] * 0.01, (1, 7)))
    rows[3]["actions"] += 100
    meta = rows[3]["action_metadata"]
    if boundary == "reset_hold":
        meta["action_source"] = boundary
    elif boundary == "epoch":
        meta["control_epoch"] = 1
    elif boundary == "gap":
        meta["reference_at_monotonic_s"] += 1
    else:
        meta["control_source"] = boundary
        rows[3]["is_hil"] = boundary == "human"
    result, metrics = apply_motion_reward(rows, CFG)
    assert metrics["reward/motion_penalty"] == 0
    assert result[3]["rewards"] == 0


def test_submission_switch_does_not_reset_motion_derivatives():
    rows = episode(np.tile((np.arange(8) % 2)[:, None] * 0.05, (1, 7)))
    for i, row in enumerate(rows):
        row["action_metadata"]["submission_id"] = str(i)
    _, metrics = apply_motion_reward(rows, CFG)
    assert metrics["motion/evaluated_steps"] == 7
    assert metrics["reward/acceleration_penalty"] > 0


def test_reward_version_guards_resume_and_keeps_old_manifest(tmp_path):
    with pytest.raises(ValueError, match="new EXPO_RUN_NAME"):
        bind_reward_version(tmp_path, CFG, resuming=True)
    bind_reward_version(tmp_path, CFG, resuming=False)
    bind_reward_version(tmp_path, CFG, resuming=True)
    for other in [None, {**CFG, "velocity_weight": 0.04}]:
        with pytest.raises(ValueError, match="saved replay"):
            bind_reward_version(tmp_path, other, resuming=True)
    bind_reward_version(tmp_path, CFG, resuming=True)


@pytest.mark.parametrize(
    "values",
    [
        dict(velocity_weight=float("nan")),
        dict(acceleration_soft_rad_s2=21),
        dict(control_hz=10),
        dict(velocity_weight=400),
    ],
)
def test_invalid_reward_config_fails_before_rollout(values):
    with pytest.raises(ValueError):
        MotionReward(**values)


@pytest.mark.parametrize("success,terminal", [(True, 1.0), (False, -0.5), (False, -1.0)])
def test_actual_training_branch_shapes_before_insert_and_preserves_outcome(monkeypatch, success, terminal):
    import single_franka.rtc_rollout as rtc

    rows = episode(np.tile((np.arange(8) % 2)[:, None] * 0.05, (1, 7)))
    rows[-1]["rewards"] = terminal
    completed = dict(
        transitions=rows,
        success=success,
        human_assisted=False,
        reward_events=[],
        episode_id="one",
        control_timing={},
    )
    monkeypatch.setattr(rtc, "collect_episode", lambda *args, **kwargs: completed)
    tree = ast.parse((Path(__file__).parents[1] / "train_pi_robo_async.py").read_text())
    branch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "local_rtc"
        and any(
            isinstance(child, ast.Name) and child.id == "collect_episode"
            for child in ast.walk(node)
        )
    )
    wrapper = ast.parse("for _ in range(1):\n    pass\n")
    wrapper.body[0].body = [branch]
    ast.fix_missing_locations(wrapper)
    sink, processor, log = Mock(), Mock(), Mock()
    log.ep_count = 0
    processor.replay_buffer = NS(_size=400)
    namespace = dict(
        local_rtc=True,
        external_actor=False,
        phase=lambda *args, **kwargs: nullcontext(),
        time=time,
        logging=logging,
        _schedule=None,
        _update_error=[None],
        env=Mock(),
        sink=sink,
        batch_processor=processor,
        episode_log=NS(reset=Mock()),
        training_log=log,
        buffer_lock=nullcontext(),
        _episode_done=threading.Event(),
        _can_update=threading.Event(),
        replay_buffer=NS(_size=400),
        FLAGS=NS(
            config_task=NS(
                auto_reset_steps=400,
                max_episode_steps=1200,
                motion_reward=CFG,
                milestone_rewards={},
            ),
            batch_size=8,
            max_steps=8,
        ),
        start_step=0,
        rtc_total_steps=0,
        sample_local_rtc=Mock(),
        _actor_agent=Mock(),
    )
    exec(compile(wrapper, "<actual RTC training branch>", "exec"), namespace)
    saved = [call.args[1] for call in sink.record_transition.call_args_list]
    assert len(saved) == 8 and sum(r["rewards"] for r in saved) < terminal
    processor.on_episode_done.assert_called_once_with(success)
    assert log.on_episode_done.call_args.args[1] is success
    assert log.on_episode_done.call_args.args[2]["reward/motion_penalty"] > 0

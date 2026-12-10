import ast
from contextlib import nullcontext
import importlib.util
import logging
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "batch_schedule", ROOT / "expo_ft/utils/update_schedule.py"
)
schedule_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(schedule_module)


def schedule(episodes_per_batch=20):
    return schedule_module.EpisodeUpdateSchedule(
        threading.Condition(),
        0,
        episodes_per_batch=episodes_per_batch,
        updates_per_batch=20,
    )


@pytest.mark.parametrize("episodes_per_batch", [10, 20])
def test_actual_collection_branch_skips_discards_and_publishes_only_after_full_batch(
    monkeypatch,
    caplog,
    episodes_per_batch,
):
    from single_franka import rtc_rollout

    caplog.set_level(logging.INFO)
    budget = schedule(episodes_per_batch)
    published, transfers, updates = [None], [], []
    attempts = iter(range(episodes_per_batch + 2))

    def collect(*args, **kwargs):
        attempt = next(attempts)
        assert budget.completed == 0
        if attempt in (2, 7):
            return dict(episode_id=str(attempt), discarded=True, reason="operator")
        rows = [
            dict(
                rewards=float(i == 59),
                is_hil=i == 30,
                action_metadata=dict(control_source="human" if i == 30 else "policy"),
            )
            for i in range(60)
        ]
        return dict(
            episode_id=str(attempt),
            transitions=rows,
            success=True,
            human_assisted=True,
            reward_events=[],
            control_timing={},
        )

    def drain(check):
        check()
        while budget.runnable():
            budget.begin()
            updates.append(1)
            if not budget.pending:
                published[0] = "trained-policy"
            budget.finish()

    budget.wait = drain
    monkeypatch.setattr(rtc_rollout, "collect_episode", collect)
    tree = ast.parse((ROOT / "train_pi_robo_async.py").read_text())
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
    wrapper = ast.parse(f"for _ in range({episodes_per_batch + 2}):\n    pass\n")
    wrapper.body[0].body = [branch]
    ast.fix_missing_locations(wrapper)
    sink, processor, env = Mock(), Mock(), Mock()
    processor.update_blocked_reason.return_value = None
    phases = Mock(side_effect=lambda *a, **kw: nullcontext())
    timing = Mock()
    scope = dict(
        local_rtc=True,
        external_actor=True,
        phase=phases,
        nullcontext=nullcontext,
        time=time,
        logging=logging,
        _schedule=budget,
        env=env,
        sink=sink,
        batch_processor=processor,
        episode_log=NS(reset=Mock()),
        training_log=NS(ep_count=0, on_episode_done=Mock()),
        buffer_lock=nullcontext(),
        _episode_done=threading.Event(),
        _can_update=threading.Event(),
        _env_step=[0],
        start_step=0,
        rtc_total_steps=0,
        sample_local_rtc=Mock(),
        _actor_agent=None,
        _publish_condition=threading.Condition(),
        _published=published,
        policy_version=[0],
        publish_local_policy=lambda policy, version: transfers.append(
            (policy, version)
        ),
        check_update_error=lambda: None,
        timing_recorder=timing,
        FLAGS=NS(
            config_task=NS(
                auto_reset_steps=3600, max_episode_steps=3600, milestone_rewards={}
            ),
            max_steps=100000,
            batch_size=64,
        ),
    )
    exec(compile(wrapper, "<production RTC collection branch>", "exec"), scope)
    assert budget.accepted_episodes == episodes_per_batch and budget.completed == 20
    assert len(updates) == 20 and transfers == [("trained-policy", 1)]
    assert sink.record_transition.call_count == episodes_per_batch * 60
    assert (
        sum(call.args[1]["is_hil"] for call in sink.record_transition.call_args_list)
        == episodes_per_batch
    )
    assert (
        sum(call.args[1]["rewards"] for call in sink.record_transition.call_args_list)
        == episodes_per_batch
    )
    assert processor.on_episode_done.call_count == episodes_per_batch
    assert (
        sum(
            call.args[0] == "rtc_discard_ack"
            for call in env.client._call_operation.call_args_list
        )
        == 2
    )
    update_phases = [
        c for c in phases.call_args_list if c.args[0] == "episode_updates_total"
    ]
    assert len(update_phases) == 1 and update_phases[0].kwargs["earned"] == 20
    budgets = [
        c.kwargs
        for c in timing.record.call_args_list
        if c.args == ("budget", "episode_updates")
    ]
    assert [row["earned"] for row in budgets] == [0] * (episodes_per_batch - 1) + [20]
    assert [row["accepted_episodes"] for row in budgets] == list(
        range(1, episodes_per_batch + 1)
    )
    assert all(row["episodes_per_batch"] == episodes_per_batch for row in budgets)
    assert [
        c.kwargs["accepted_episodes"] for c in sink.flush_episode.call_args_list
    ] == list(range(1, episodes_per_batch + 1))
    assert (
        f"Collection progress: 2/{episodes_per_batch} accepted episodes" in caplog.text
    )
    assert "No learner update this episode" in caplog.text


def test_resumed_budget_finishes_and_installs_before_first_robot_reset():
    budget = schedule()
    for _ in range(20):
        budget.add_episode(2700, ready=True)
    for _ in range(7):
        budget.begin()
        budget.finish()
    budget.pause()
    order, published = [], [None]

    def drain(check):
        while budget.runnable():
            budget.begin()
            budget.finish()
        assert budget.completed == 20
        order.append("training_finished")
        published[0] = "trained-policy"

    budget.wait = drain
    tree = ast.parse((ROOT / "train_pi_robo_async.py").read_text())
    block = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Try)
        and node.body
        and isinstance(node.body[0], ast.If)
        and ast.unparse(node.body[0].test)
        == "resuming and _schedule is not None and _schedule.pending"
    )
    scope = dict(
        resuming=True,
        _schedule=budget,
        buffer_lock=nullcontext(),
        batch_processor=NS(update_blocked_reason=lambda: None),
        _can_update=threading.Event(),
        phase=lambda *a, **kw: nullcontext(),
        start_step=54000,
        check_update_error=lambda: None,
        external_actor=True,
        _publish_condition=threading.Condition(),
        _published=published,
        policy_version=[1],
        publish_local_policy=lambda *a: order.append("policy_installed"),
        env=NS(reset=lambda: order.append("robot_reset")),
    )
    exec(
        compile(
            ast.Module(body=block.body[:2], type_ignores=[]),
            "<production resume boundary>",
            "exec",
        ),
        scope,
    )
    assert order == ["training_finished", "policy_installed", "robot_reset"]
    assert budget.completed == 20 and budget.pending == 0


def test_resume_during_collection_keeps_untrained_editor_disabled():
    budget = schedule()
    for _ in range(10):
        budget.add_episode(2700, ready=True)
    tree = ast.parse((ROOT / "train_pi_robo_async.py").read_text())
    assignment = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "policy_version"
            for target in node.targets
        )
    )
    scope = dict(resuming=True, _schedule=budget)
    exec(
        compile(
            ast.Module(body=[assignment], type_ignores=[]),
            "<production initial policy version>",
            "exec",
        ),
        scope,
    )
    assert scope["policy_version"] == [0]


def test_final_checkpoint_uses_complete_episode_boundary_and_avoids_duplicate_save():
    tree = ast.parse((ROOT / "train_pi_robo_async.py").read_text())
    block = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(child, ast.Name) and child.id == "final_checkpoint_step"
            for child in ast.walk(node)
        )
    )
    for existing in ([], [62100]):
        save = Mock()
        scope = dict(
            FLAGS=NS(checkpoint_model=True, max_steps=60000),
            start_step=0,
            rtc_total_steps=62100,
            local_rtc=True,
            _schedule=schedule(),
            checkpoint_manager=NS(all_steps=lambda: existing),
            _actor_agent=None,
            _save_from_update_thread=save,
        )
        exec(
            compile(
                ast.Module(body=[block], type_ignores=[]),
                "<production final checkpoint>",
                "exec",
            ),
            scope,
        )
        if existing:
            save.assert_not_called()
        else:
            assert save.call_args.args[-1] == 62100

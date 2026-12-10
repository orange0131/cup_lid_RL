import importlib.util
from pathlib import Path
import threading

import pytest

spec = importlib.util.spec_from_file_location(
    "tested_update_schedule",
    Path(__file__).parents[1] / "expo_ft/utils/update_schedule.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
EpisodeUpdateSchedule = module.EpisodeUpdateSchedule


def test_k_counts_accepted_transitions_and_keeps_fractional_credit():
    schedule = EpisodeUpdateSchedule(threading.Condition(), 20)
    assert schedule.add_episode(19, ready=True) == 0
    assert schedule.add_episode(22, ready=True) == 2
    assert schedule.pending == 2 and schedule.remainder == 1
    for _ in range(2):
        schedule.begin()
        schedule.finish()
    schedule.wait(lambda: None)
    assert schedule.snapshot() == dict(
        version=1, k=20, collected=41, completed=2, pending=0, remainder=1
    )


def test_no_success_keeps_credits_until_a_usable_episode_arrives():
    schedule = EpisodeUpdateSchedule(threading.Condition(), 20)
    schedule.add_episode(80, ready=False)
    schedule.wait(lambda: None)
    assert not schedule.runnable()
    assert schedule.add_episode(20, ready=True) == 1
    assert schedule.pending == 5
    critic_steps = actor_steps = 0
    while schedule.runnable():
        schedule.begin()
        critic_steps += 20
        actor_steps += 1
        schedule.finish()
    assert (critic_steps, actor_steps) == (100, 5)


def test_checkpoint_restores_pending_and_remainder_without_reearning(tmp_path):
    schedule = EpisodeUpdateSchedule(threading.Condition(), 20)
    schedule.add_episode(45, ready=True)
    schedule.begin()
    with pytest.raises(RuntimeError, match="completed"):
        schedule.save(tmp_path)
    schedule.finish()
    schedule.save(tmp_path)
    restored = EpisodeUpdateSchedule(threading.Condition(), 20)
    restored.restore(tmp_path)
    assert restored.snapshot() == schedule.snapshot()
    assert restored.add_episode(15, ready=True) == 1
    assert restored.pending == 2 and restored.remainder == 0
    with pytest.raises(ValueError, match="does not match"):
        EpisodeUpdateSchedule(threading.Condition(), 25).restore(tmp_path)


def test_checkpoint_metadata_restores_without_sidecar(tmp_path):
    schedule = EpisodeUpdateSchedule(threading.Condition(), 20)
    schedule.add_episode(45, ready=True)
    schedule.begin()
    schedule.finish()
    metadata = schedule.checkpoint_metadata()

    restored = EpisodeUpdateSchedule(threading.Condition(), 20)
    restored.restore(tmp_path, metadata=metadata)
    assert restored.snapshot() == schedule.snapshot()

    # The atomic metadata is authoritative even if an old sidecar is stale.
    (tmp_path / "update_schedule.json").write_text(
        '{"version": 1, "k": 20, "collected": 20, "completed": 1, '
        '"pending": 0, "remainder": 0}\n'
    )
    restored_again = EpisodeUpdateSchedule(threading.Condition(), 20)
    restored_again.restore(tmp_path, metadata=metadata)
    assert restored_again.snapshot() == schedule.snapshot()


def test_legacy_checkpoint_requires_new_run(tmp_path):
    with pytest.raises(ValueError, match="new run"):
        EpisodeUpdateSchedule(threading.Condition(), 20).restore(tmp_path)


def test_wait_propagates_worker_failure():
    schedule = EpisodeUpdateSchedule(threading.Condition(), 20)
    schedule.add_episode(20, ready=True)

    def check():
        raise RuntimeError("GPU update failed")

    with pytest.raises(RuntimeError, match="GPU update failed"):
        schedule.wait(check)


def batch_schedule(*, condition=None, episodes_per_batch=20):
    return EpisodeUpdateSchedule(
        condition or threading.Condition(),
        0,
        episodes_per_batch=episodes_per_batch,
        updates_per_batch=20,
    )


@pytest.mark.parametrize("episodes_per_batch", [10, 20])
def test_full_batch_releases_twenty_updates_independent_of_length(episodes_per_batch):
    schedule = batch_schedule(episodes_per_batch=episodes_per_batch)
    for index in range(episodes_per_batch - 1):
        assert schedule.add_episode(3600 if index % 2 else 500, ready=True) == 0
        assert not schedule.runnable() and schedule.pending == 0
        schedule.wait(lambda: None)
    assert schedule.add_episode(3600, ready=True) == 20
    for _ in range(20):
        schedule.begin()
        schedule.finish()
    state = schedule.snapshot()
    assert state["completed"] == 20 and state["pending"] == 0
    assert (
        state["accepted_episodes"] == episodes_per_batch
        and state["episodes_in_batch"] == 0
    )
    for _ in range(episodes_per_batch - 1):
        assert schedule.add_episode(3600, ready=True) == 0
    assert schedule.add_episode(3600, ready=True) == 20


@pytest.mark.parametrize("episodes_per_batch", [10, 20])
def test_full_120_second_batch_never_earns_k40_credits(episodes_per_batch):
    schedule = batch_schedule(episodes_per_batch=episodes_per_batch)
    for _ in range(episodes_per_batch):
        schedule.add_episode(3600, ready=True)
    assert schedule.collected == episodes_per_batch * 3600
    assert schedule.pending == 20 and schedule.k == 0


def test_batch_checkpoint_preserves_collection_progress_and_remaining_budget(tmp_path):
    schedule = batch_schedule()
    for _ in range(19):
        schedule.add_episode(2700, ready=True)
    schedule.save(tmp_path)
    resumed = batch_schedule()
    resumed.restore(tmp_path)
    assert resumed.snapshot() == schedule.snapshot()
    assert resumed.add_episode(1000, ready=True) == 20
    for _ in range(7):
        resumed.begin()
        resumed.finish()
    metadata = resumed.checkpoint_metadata()
    restored = batch_schedule()
    restored.restore(tmp_path, metadata=metadata)
    assert restored.pending == 13 and restored.completed == 7
    assert restored.snapshot() == metadata
    with pytest.raises(ValueError, match="does not match"):
        EpisodeUpdateSchedule(threading.Condition(), 40).restore(tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        EpisodeUpdateSchedule(
            threading.Condition(), 0, episodes_per_batch=20, updates_per_batch=10
        ).restore(tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        batch_schedule(episodes_per_batch=10).restore(tmp_path)


def test_batch_with_no_rl_windows_waits_for_data_without_losing_budget():
    schedule = batch_schedule()
    for _ in range(20):
        schedule.add_episode(1, ready=False)
    assert schedule.pending == 20 and not schedule.runnable()
    schedule.wait(lambda: None)
    assert schedule.add_episode(90, ready=True) == 0
    assert schedule.runnable() and schedule.pending == 20


@pytest.mark.parametrize(
    "k,episodes,updates",
    [(40, 20, 20), (0, 20, 0), (0, 0, 20), (0, 20, -1), (True, 20, 20)],
)
def test_invalid_or_ambiguous_batch_budgets_are_rejected(k, episodes, updates):
    with pytest.raises(ValueError):
        EpisodeUpdateSchedule(
            threading.Condition(),
            k,
            episodes_per_batch=episodes,
            updates_per_batch=updates,
        )

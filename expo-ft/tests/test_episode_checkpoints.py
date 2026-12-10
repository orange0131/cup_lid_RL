from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import expo_ft.agents  # noqa: F401
from expo_ft.utils import loop_utils
from expo_ft.utils.loop_utils import EpisodeSink


def make_sink(monkeypatch, **kwargs):
    monkeypatch.setattr(loop_utils.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    save, manager = Mock(), Mock()
    options = dict(checkpoint_interval=0, checkpoint_episode_interval=20, start_step=0)
    options.update(kwargs)
    sink = EpisodeSink(
        Mock(),
        Lock(),
        manager,
        None,
        save,
        save_buffer=False,
        checkpoint_model=True,
        **options,
    )
    return sink, save


def test_episode_checkpoints_save_only_at_twenty_and_forty(monkeypatch):
    sink, save = make_sink(monkeypatch)
    monkeypatch.setattr(sink, "_flush_logs", lambda: None)
    step = 0
    for episode in range(1, 41):
        step += 3600 if episode % 2 else 500
        sink.flush_episode(step, "trained-agent", accepted_episodes=episode)
        assert save.call_count == episode // 20
    assert [call.args[2] for call in save.call_args_list] == [41000, 82000]
    sink.flush_episode(step, "trained-agent", accepted_episodes=40)
    assert save.call_count == 2


def test_restored_episode_count_keeps_original_checkpoint_cadence(monkeypatch):
    sink, save = make_sink(monkeypatch, start_step=41000)
    for episode in range(21, 40):
        sink.maybe_save_checkpoint(41000 + episode, None, accepted_episodes=episode)
    save.assert_not_called()
    sink.maybe_save_checkpoint(42000, None, accepted_episodes=40)
    save.assert_called_once()


def test_legacy_step_checkpoints_still_work(monkeypatch):
    sink, save = make_sink(
        monkeypatch, checkpoint_episode_interval=0, checkpoint_interval=400
    )
    sink.maybe_save_checkpoint(399, None)
    save.assert_not_called()
    sink.maybe_save_checkpoint(400, None)
    save.assert_called_once()


def test_checkpoint_intervals_cannot_be_mixed(monkeypatch):
    with pytest.raises(ValueError, match="cannot be combined"):
        make_sink(monkeypatch, checkpoint_interval=400)


def test_episode_checkpoint_requires_explicit_accepted_count(monkeypatch):
    sink, save = make_sink(monkeypatch)
    with pytest.raises(ValueError, match="accepted episode count"):
        sink.maybe_save_checkpoint(72000, None)
    save.assert_not_called()

"""Run the dual learner loop with the real schedule and no devices or recordings."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_two_collection_batches(tmp_path, monkeypatch):
    from dual import learner, replay

    class Finished(Exception):
        pass

    inbox = tmp_path / "accepted"
    inbox.mkdir()
    monkeypatch.setattr(learner, "WORK", tmp_path)
    manager = Mock()
    monkeypatch.setattr(learner, "initialize_checkpoint_dir", lambda *a, **kw: (manager, False))
    monkeypatch.setattr(learner, "bind_expert_contract", Mock())
    monkeypatch.setattr(learner, "Experts", lambda *a: SimpleNamespace(size=100))
    build = Mock(return_value=SimpleNamespace(actor=None))
    monkeypatch.setattr(learner, "build", build)
    monkeypatch.setattr(replay, "transitions", lambda file: iter([file.name]))
    buffer = Mock()
    monkeypatch.setattr(learner, "buffer", lambda *a: buffer)
    monkeypatch.setattr(learner, "processor", Mock())
    monkeypatch.setattr(learner, "save_checkpoint", Mock())
    updates, published = [], []

    def train(agent, processor, utd, index):
        assert utd == 20
        assert buffer.insert.call_count == 10 * (1 + (index - 1) // 20)
        updates.append(index)
        return agent

    def publish(agent, cfg, n):
        published.append((n, len(updates)))
        if n == 20:
            raise Finished

    def next_episode(seconds):
        count = len(list(inbox.glob("*.npz")))
        assert count < 20
        assert build.call_count == int(count >= 10)
        assert len(updates) == 20 * (count // 10)
        (inbox / f"{count:064x}.npz").write_bytes(b"fixture")

    monkeypatch.setattr(learner, "train", train)
    monkeypatch.setattr(learner, "publish", publish)
    monkeypatch.setattr(learner, "time", SimpleNamespace(sleep=next_episode))
    with pytest.raises(Finished):
        learner.run(None, None, None)
    assert published == [(10, 20), (20, 40)]
    assert updates == list(range(1, 41))
    assert manager.wait_until_finished.call_count == 2

"""Native action evidence through the same embodiment and runner used by Inspect."""

import json
import sys

import numpy as np
import pytest
from inspect_robots import Action
from inspect_robots.errors import EmbodimentFault
from lia_robodojo.configuration import RunConfig
from lia_robodojo.embodiment import RoboDojoEmbodiment
from lia_robodojo.runner import run
from lia_robodojo.task import make_task
from lia_workbench.record.journal import Journal, verify


def config(tmp_path, name="recorded"):
    return RunConfig(
        synthetic=True,
        worker_python=sys.executable,
        output_root=str(tmp_path),
        run_id=name,
    )


@pytest.mark.parametrize("failure", [False, True])
def test_native_request_is_durable_before_rpc_and_terminal_replays(tmp_path, failure):
    cfg = config(tmp_path)
    with Journal(tmp_path / "journal", run_id=cfg.run_id, metadata={}) as journal:
        body = RoboDojoEmbodiment(cfg, journal=journal)
        try:
            obs = body.reset(make_task(cfg).scenes[0])
            real_call = body.client.call

            def call(method, **kwargs):
                if method == "step":
                    with Journal.open(journal.path) as reader:
                        requests = [
                            e
                            for e in reader.events()
                            if e["kind"] == "operation_requested"
                        ]
                        assert len(requests) == 1
                        assert (
                            reader.operation(requests[0]["operation_id"])["status"]
                            == "accepted"
                        )
                    if failure:
                        raise ConnectionError("worker disconnected after dispatch")
                return real_call(method, **kwargs)

            body.client.call = call
            action = Action(np.array([0.0] * 6 + [0.5] + [0.0] * 6 + [0.5]))
            if failure:
                with pytest.raises(EmbodimentFault):
                    body.step(action)
            else:
                body.step(action)
            terminal = next(
                e for e in journal.events() if e["kind"] == "operation_terminal"
            )
            with Journal.open(journal.path) as reader:
                result = reader.wait(terminal["operation_id"], timeout_s=0)
                assert result["status"] == ("failed" if failure else "succeeded")
                assert (
                    reader.subscribe(after=terminal["sequence"] - 1, timeout_s=0)[0]
                    == terminal
                )
                assert result["result"]["target_arrival"] is None
                if failure:
                    assert result["result"]["physical_stop_confirmed"] is False
                else:
                    assert result["result"]["native_outcome"]["physics_steps"] == 10
                    assert result["result"]["native_outcome"]["success"] is False
        finally:
            body.finish()
            journal.finish("failed" if failure else "completed")
    assert verify(tmp_path / "journal")["operations"] == 1


def test_runner_links_trials_scores_and_exclusions_to_one_journal(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LIA_ROBODOJO_SYNTHETIC_EXCLUSIONS", "[1]")
    from dataclasses import replace

    directory = run(replace(config(tmp_path), layout_ids=(0, 1)))
    assert verify(directory / "journal")["operations"] == 6
    with Journal.open(directory / "journal") as reader:
        assert reader.run()["status"] == "completed"
        events = reader.events()
        assert sum(e["kind"] == "observation" for e in events) == 8
        assert any(
            e["kind"] == "layout_excluded" and e["payload"]["layout_id"] == 1
            for e in events
        )
        assert any(
            e["kind"] == "inspect_trial" and e["payload"]["status"] == "error"
            for e in events
        )
        artifacts = [e["payload"]["path"] for e in events if e["kind"] == "artifact"]
        assert "../normalized-results.json" in artifacts
        assert all((directory / "journal" / p).exists() for p in artifacts)
        assert reader.run()["details"]["physical_stop_confirmed"] is False


def test_startup_failure_finishes_journal_and_preserves_original_error(tmp_path):
    with pytest.raises(ModuleNotFoundError):
        run(config(tmp_path), policy_factory="missing_external_policy:create")
    path = tmp_path / "recorded/journal"
    assert verify(path)["status"] == "failed"
    with Journal.open(path) as reader:
        assert "ModuleNotFoundError" in reader.run()["details"]["error"]


def test_failed_intent_persistence_never_dispatches_action(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    with Journal(tmp_path / "journal", run_id=cfg.run_id, metadata={}) as journal:
        body = RoboDojoEmbodiment(cfg, journal=journal)
        try:
            body.reset(make_task(cfg).scenes[0])
            calls = []
            real_call = body.client.call

            def call(method, **kwargs):
                calls.append(method)
                return real_call(method, **kwargs)

            monkeypatch.setattr(body.client, "call", call)

            def unavailable(*args, **kwargs):
                raise OSError("journal unavailable")

            monkeypatch.setattr(journal, "start_operation", unavailable)
            with pytest.raises(OSError, match="journal unavailable"):
                body.step(Action(np.array([0.0] * 6 + [0.5] + [0.0] * 6 + [0.5])))
            assert "step" not in calls
        finally:
            body.finish()
            journal.finish("failed")


def test_journal_paths_remain_readable_after_run_relocation(tmp_path):
    import shutil

    directory = run(config(tmp_path))
    moved = tmp_path / "moved"
    shutil.move(directory, moved)
    with Journal.open(moved / "journal") as reader:
        for event in reader.events():
            payload = event["payload"]
            if event["kind"] == "worker_closed":
                assert (reader.path / payload["log"]).is_file()
            if event["kind"] == "inspect_result":
                assert (reader.path / payload["log_dir"]).is_dir()
                assert str(directory) not in json.dumps(payload)

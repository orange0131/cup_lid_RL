"""Headless Inspect evaluation and evidence capture."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys
import uuid

from inspect_robots import eval as inspect_eval
from inspect_robots.controller import DefaultController
from inspect_robots.logging import JsonLogSink, NullSink

from .artifacts import validate_run
from .configuration import RunConfig, file_hash
from .benchmark import layouts
from .embodiment import NativeBoundsApprover, RoboDojoEmbodiment
from lia_robodojo.policies import HoldPolicy
from .protocol import RemoteError
from lia_workbench.record.storage import atomic_json
from lia_workbench.record.trials import save_record
from lia_workbench.record.journal import Journal
from lia_workbench.record.codec import encode
from .scoring import recorded_outcome
from .task import make_task


def run(
    config: RunConfig,
    *,
    policy_factory: str | None = None,
    chunk_size: int = 1,
    suite_identity: dict | None = None,
) -> Path:
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    config = config.resolved()
    config = replace(
        config,
        run_id=config.run_id
        or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        + "-"
        + uuid.uuid4().hex[:8],
    )
    directory = Path(config.output_root) / config.run_id
    directory.mkdir(parents=True, exist_ok=False)
    embodiment = None
    journal = None
    manifest = {
        "schema_version": 1,
        "run_id": config.run_id,
        "model_reference": config.model_reference,
        "task": config.task,
        "benchmark_seed": config.benchmark_seed,
        "config": asdict(config),
        "requested_layout_ids": list(config.layout_ids),
        "completed_layout_ids": [],
        "exclusions": [],
        "replacements": [],
        "synthetic": config.synthetic,
        "scope": "synthetic_contract_check"
        if config.synthetic
        else "integration_smoke",
        "status": "running",
        "policy_factory": policy_factory or "lia_hold",
        "workers": [],
        "inspect_eval_seed": config.inspect_eval_seed,
        "controller": {"class": "DefaultController", "chunk_size": chunk_size},
        "approver": "NativeBoundsApprover (reject; no action modification)",
    }
    if suite_identity:
        manifest["suite"] = suite_identity
    atomic_json(directory / "manifest.json", manifest)
    try:
        journal = Journal(
            directory / "journal",
            run_id=config.run_id,
            metadata={
                "benchmark": "robodojo",
                "config": asdict(config),
                "suite": suite_identity,
            },
        )
        manifest["journal_path"] = "journal"
        pool = (
            tuple(range(max(config.layout_ids) + len(config.layout_ids) + 32))
            if config.synthetic
            else tuple(
                item["layout_id"]
                for item in layouts(
                    config.source_root, config.task, config.benchmark_seed
                )
            )
        )
        if not set(config.layout_ids).issubset(pool):
            raise ValueError(
                "requested layout IDs are missing from the official asset revision"
            )

        def new_body():
            return RoboDojoEmbodiment(
                replace(config, layout_ids=pool),
                run_dir=directory,
                journal=journal,
                worker_log=directory
                / "workers"
                / f"{len(manifest['workers']):03d}.log",
            )

        def finish_worker(disposition):
            receipt = embodiment.finish()
            manifest["workers"].append(
                {
                    "log": str(Path(receipt["log"]).relative_to(directory)),
                    "exit_code": receipt["exit_code"],
                    "disposition": disposition,
                }
            )
            journal.append(
                "worker_closed",
                {
                    **manifest["workers"][-1],
                    "log": "../" + manifest["workers"][-1]["log"],
                    "physical_stop_confirmed": False,
                },
            )
            atomic_json(directory / "manifest.json", manifest)

        embodiment = new_body()
        manifest["source"] = embodiment.description["identity"]
        manifest["bridge"] = embodiment.bridge
        manifest["embodiment"] = embodiment.description
        journal.append(
            "benchmark_identity",
            {
                "source": manifest["source"],
                "bridge": manifest["bridge"],
                "embodiment": manifest["embodiment"],
            },
        )
        atomic_json(directory / "manifest.json", manifest)
        if policy_factory:
            module, name = policy_factory.split(":", 1)
            policy = getattr(importlib.import_module(module), name)(
                embodiment.info, config
            )
        else:
            policy = HoldPolicy(embodiment.info, chunk_size=chunk_size)

        def capture(record, scene):
            recorded_outcome(
                record
            )  # Never persist an incomplete trial as a scored episode.
            record.metadata["robodojo_scene"] = dict(scene.metadata)
            save_record(
                directory / "records" / f"{scene.id}-epoch{record.epoch}.json", record
            )
            manifest["completed_layout_ids"].append(scene.metadata["layout_id"])
            if manifest.get("runtime", embodiment.runtime) != embodiment.runtime:
                raise ValueError("worker runtime changed during layout recovery")
            manifest["runtime"] = embodiment.runtime
            atomic_json(directory / "manifest.json", manifest)

        class ErrorRecords(NullSink):
            def on_trial_end(self, record):
                journal.append(
                    "inspect_trial",
                    {
                        "scene_id": record.scene_id,
                        "epoch": record.epoch,
                        "status": record.status,
                        "error": str(record.error) if record.error else None,
                    },
                )
                if record.status != "success":
                    record.metadata["robodojo_run_id"] = config.run_id
                    save_record(
                        directory
                        / "failed-trials"
                        / f"{record.scene_id}-epoch{record.epoch}.json",
                        record,
                    )

        pending = list(config.layout_ids)
        attempted = set()
        while pending:
            layout_id = pending.pop(0)
            attempted.add(layout_id)
            task = make_task(replace(config, layout_ids=(layout_id,)))
            log_dir = directory / "inspect" / task.scenes[0].id
            logs = inspect_eval(
                task,
                policy,
                embodiment,
                controller=DefaultController(),
                approver=NativeBoundsApprover(embodiment.info.action_space),
                log_dir=str(log_dir),
                seed=config.inspect_eval_seed,
                fail_on_error=True,
                sinks=[JsonLogSink(str(log_dir)), ErrorRecords()],
                store_frames=True,
                before_scoring=capture,
                policy_checkpoint=config.model_reference,
                environment_revision=embodiment.info.environment_revision,
            )
            journal.append(
                "inspect_result",
                {
                    "layout_id": layout_id,
                    "logs": [
                        {
                            "status": log.status,
                            "error": str(log.error) if log.error else None,
                            "results": encode(log.results, journal),
                        }
                        for log in logs
                    ],
                    "log_dir": "../" + str(log_dir.relative_to(directory)),
                },
            )
            if (
                len(logs) != 1
                or logs[0].status != "success"
                or len(logs[0].samples) != 1
            ):
                error = embodiment.last_error
                if not isinstance(error, RemoteError) or error.code not in (
                    "unstable_layout",
                    "physx_broken_layout",
                ):
                    raise RuntimeError(
                        f"Inspect trial failed: {logs[0].error if logs else error}"
                    ) from error
                manifest["exclusions"].append(
                    {"layout_id": layout_id, "reason": error.code, "error": str(error)}
                )
                journal.append("layout_excluded", manifest["exclusions"][-1])
                finish_worker("native_layout_excluded")
                replacement = next(
                    (i for i in pool if i not in attempted and i not in pending), None
                )
                if replacement is None:
                    raise RuntimeError(
                        "official layout pool exhausted after native exclusions"
                    )
                manifest["replacements"].append(replacement)
                journal.append(
                    "layout_replacement",
                    {
                        "excluded_layout_id": layout_id,
                        "replacement_layout_id": replacement,
                    },
                )
                pending.insert(0, replacement)
                embodiment = new_body()
                if (
                    embodiment.description["identity"] != manifest["source"]
                    or embodiment.bridge != manifest["bridge"]
                ):
                    raise ValueError(
                        "upstream or assets changed during layout recovery"
                    )
        finish_worker("completed")
        manifest["worker_exit_code"] = embodiment.worker_result["exit_code"]
        manifest["status"] = "completed"
        atomic_json(directory / "manifest.json", manifest)
        atomic_json(directory / "normalized-results.json", validate_run(directory))
        return directory
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        atomic_json(directory / "manifest.json", manifest)
        raise
    finally:
        try:
            if embodiment is not None:
                primary_failure = sys.exc_info()[0] is not None
                try:
                    embodiment.finish()
                except BaseException as exc:
                    manifest.update(
                        status="failed", cleanup_error=f"{type(exc).__name__}: {exc}"
                    )
                    if not primary_failure:
                        manifest["error"] = manifest["cleanup_error"]
                        raise
                finally:
                    manifest["worker_exit_code"] = embodiment.worker_result["exit_code"]
                    atomic_json(directory / "manifest.json", manifest)
        finally:
            if journal is not None:
                try:
                    # The legacy manifest is a compatibility snapshot; terminal authority is Journal.
                    for pattern in (
                        "manifest.json",
                        "normalized-results.json",
                        "records/*.json",
                        "failed-trials/*.json",
                        "inspect/**/*.json",
                        "native/**/*",
                        "workers/*.log",
                    ):
                        for path in sorted(directory.glob(pattern)):
                            if path.is_file():
                                journal.append(
                                    "artifact",
                                    {
                                        "path": "../"
                                        + str(path.relative_to(directory)),
                                        "size_bytes": path.stat().st_size,
                                        "sha256": file_hash(path),
                                    },
                                )
                    journal.finish(
                        manifest["status"],
                        details={
                            "error": manifest.get("error"),
                            "cleanup_error": manifest.get("cleanup_error"),
                            "worker_exit_code": manifest.get("worker_exit_code"),
                            "physical_stop_confirmed": False,
                            "completed_layout_ids": manifest["completed_layout_ids"],
                        },
                    )
                finally:
                    journal.close()

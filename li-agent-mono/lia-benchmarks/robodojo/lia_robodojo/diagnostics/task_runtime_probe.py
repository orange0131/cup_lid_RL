"""Run real Inspect resets/actions for each config; cutoffs never produce scores."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from inspect_robots.controller import DefaultController
from inspect_robots.frames import FrameStore
from inspect_robots.logging import NullSink
from inspect_robots.rollout import rollout
from lia_robodojo.configuration import RunConfig, bridge_identity
from lia_robodojo.benchmark import inventory, layouts
from lia_robodojo.runtime import source_identity
from lia_robodojo.embodiment import NativeBoundsApprover, RoboDojoEmbodiment
from lia_robodojo.policies import HoldPolicy
from lia_robodojo.protocol import RemoteError
from lia_workbench.record.trials import save_record
from lia_workbench.record.storage import atomic_json
from lia_robodojo.task import make_task

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="data/benchmarks/robodojo/hold-isaac61.yaml")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--task", action="append")
parser.add_argument("--steps", type=int, default=2)
parser.add_argument(
    "--layout-attempts",
    type=int,
    default=8,
    help="replace only layouts excluded by native validation",
)
args = parser.parse_args()
if args.steps < 2:
    parser.error("at least two native actions are required")
if args.layout_attempts < 1:
    parser.error("layout-attempts must be positive")
config = RunConfig.load(args.config).resolved()
if config.synthetic:
    parser.error("this probe requires the actual native runtime")
args.output.mkdir(parents=True, exist_ok=False)
report = {
    "scope": "native_task_compatibility_probe",
    "synthetic": False,
    "benchmark_report": False,
    "runtime_profile": config.runtime_profile,
    "bridge": bridge_identity(),
    "steps_requested": args.steps,
    "benchmark_seed": config.benchmark_seed,
    "source": source_identity(config.source_root),
    "tasks": [],
}


def probe(task, entry, directory):
    pool = layouts(config.source_root, task["name"], config.benchmark_seed)
    entry["exclusions"] = []
    for item in pool[: args.layout_attempts]:
        layout = item["layout_id"]
        attempt = directory / f"layout-{layout:07d}"
        body = None
        excluded = False
        try:
            run_config = replace(
                config,
                task=task["name"],
                run_id="compat-" + task["name"],
                layout_ids=(layout,),
            )
            body = RoboDojoEmbodiment(run_config, run_dir=attempt)
            if (
                body.description["identity"] != report["source"]
                or body.bridge != report["bridge"]
            ):
                raise ValueError(
                    "source or bridge changed during the compatibility probe"
                )
            entry["source"] = body.description["identity"]
            scene = make_task(run_config).scenes[0]
            record = rollout(
                HoldPolicy(body.info, chunk_size=2),
                body,
                scene,
                max_steps=args.steps,
                epoch=0,
                seed=config.inspect_eval_seed,
                sink=NullSink(),
                controller=DefaultController(),
                approver=NativeBoundsApprover(body.info.action_space),
                frame_store=FrameStore(attempt / "frames"),
            )
            save_record(attempt / "records" / "probe.json", record)
            if record.status != "success" or len(record.steps) != args.steps:
                error = body.last_error
                if isinstance(error, RemoteError) and error.code in (
                    "unstable_layout",
                    "physx_broken_layout",
                ):
                    excluded = True
                    entry["exclusions"].append(
                        {"layout_id": layout, "reason": error.code, "error": str(error)}
                    )
                    continue
                raise RuntimeError(f"Inspect probe failed: {record.error}")
            clocks = []
            for step in record.steps:
                outcome = step.result.info["robodojo"]
                if (
                    outcome["physics_steps"] < 10
                    or outcome["policy_actions"] != step.t + 1
                ):
                    raise ValueError("native action/physics clock is invalid")
                for cam, ref in step.result_image_refs.items():
                    pixels = np.load(ref.path, allow_pickle=False)
                    if (
                        pixels.dtype != np.uint8
                        or list(pixels.shape) != body.description["cameras"][cam]
                        or pixels.std() < 1
                    ):
                        raise ValueError(
                            f"native camera {cam} did not produce usable RGB pixels"
                        )
                clocks.append(
                    {
                        key: outcome[key]
                        for key in (
                            "policy_actions",
                            "physics_step",
                            "physics_steps",
                            "sim_dt",
                            "complete",
                        )
                    }
                )
            entry.update(
                status="passed",
                layout_id=layout,
                actions=len(record.steps),
                native_terminal=bool(body.last_outcome["complete"]),
                scoring_accepted=False,
                clocks=clocks,
                reset=body.last_reset_metadata,
                runtime=body.runtime,
            )
        finally:
            if body is not None:
                receipt = body.finish()
                code = receipt["exit_code"]
                if excluded:
                    entry["exclusions"][-1]["worker_exit_code"] = code
                else:
                    entry["worker_exit_code"] = code
                    if entry["status"] == "passed" and code != 0:
                        raise RuntimeError(
                            f"native worker did not exit cleanly: {code}"
                        )
        return
    raise RuntimeError(
        "no stable native layout within layout-attempts; exclusions are retained"
    )


for task in inventory(config.source_root)["tasks"]:
    if args.task and task["name"] not in args.task:
        continue
    support = task["runtime_support"][config.runtime_profile]
    entry = {
        "task": task["name"],
        "status": "running",
        "physics_sections": task["physics_sections"],
        "support_robots": [
            r["robot_name"] for r in task["robots"] if r.get("type") == "support"
        ],
    }
    report["tasks"].append(entry)
    if not support["supported"]:
        entry.update(status="unsupported", reason=support["reason"])
        atomic_json(args.output / "report.json", report)
        continue
    directory = args.output / task["name"]
    directory.mkdir()
    try:
        probe(task, entry, directory)
    except BaseException as exc:
        entry.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        if not isinstance(exc, Exception):
            raise
    finally:
        atomic_json(args.output / "report.json", report)
        print(
            json.dumps(
                {k: v for k, v in entry.items() if k not in ("runtime", "reset")}
            ),
            flush=True,
        )
report["counts"] = {
    state: sum(t["status"] == state for t in report["tasks"])
    for state in ("passed", "failed", "unsupported")
}
atomic_json(args.output / "report.json", report)
raise SystemExit(bool(report["counts"]["failed"]))

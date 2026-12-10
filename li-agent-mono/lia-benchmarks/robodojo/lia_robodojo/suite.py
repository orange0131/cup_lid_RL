"""Explicit full-suite plans and strict official cell aggregation; never pick latest."""

from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
from pathlib import Path
import re

from .configuration import RunConfig, bridge_identity
from .benchmark import inventory, layouts
from .runtime import source_identity
from .results import read_json
from lia_workbench.record.storage import atomic_json


def protocol(root: str | Path) -> dict:
    root = Path(root).resolve()
    spec = importlib.util.spec_from_file_location(
        "robodojo_summary_protocol", root / "scripts/internal/summarize_result.py"
    )
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    configs = {t["name"]: t for t in inventory(root)["tasks"]}
    bases = {name for name, t in configs.items() if t["variant"] == "standard"}
    if bases != set(official.ALL_TASKS) or any(
        not t["joint_supported"] for t in configs.values()
    ):
        raise ValueError(
            "official inventory, reporting protocol or supported embodiments changed"
        )
    cells, jobs = [], []
    for seed in official.EXPECTED_SEEDS:
        for name in official.ALL_TASKS:
            names = (
                [name, name + "_random"]
                if name in official.GENERALIZATION_TASKS
                else [name]
            )
            count = (
                official.PAIRED_HALF_EPISODES
                if len(names) == 2
                else official.STANDALONE_EPISODES
            )
            for variant in names:
                if (
                    variant not in configs
                    or configs[variant]["episodes_per_seed"] != count
                ):
                    raise ValueError(
                        f"official evaluation count and reporting protocol disagree for {variant}"
                    )
                jobs.append(
                    {"task": variant, "benchmark_seed": seed, "episodes": count}
                )
            cells.append(
                {
                    "task": name,
                    "benchmark_seed": seed,
                    "configs": names,
                    "dimension": configs[name]["dimension"],
                    "episodes": len(names) * count,
                }
            )
    return {
        "seeds": official.EXPECTED_SEEDS,
        "jobs": jobs,
        "cells": cells,
        "episodes": sum(j["episodes"] for j in jobs),
        "cell_count": official.TOTAL_REQUIRED,
    }


def aggregate_cells(specification: dict, runs: list[dict]) -> dict:
    """Aggregate already audited runs. Unit tests supply explicitly synthetic rows."""
    expected = {(j["task"], j["benchmark_seed"]): j for j in specification["jobs"]}
    indexed, identities = {}, set()
    for run in runs:
        key = run["task"], run["benchmark_seed"]
        if (
            key not in expected
            or key in indexed
            or len(run["episodes"]) != expected[key]["episodes"]
        ):
            raise ValueError(
                "suite contains an unexpected, duplicate or incomplete task/seed run"
            )
        identities.add(
            json.dumps(
                {
                    k: run[k]
                    for k in (
                        "suite_id",
                        "model_reference",
                        "source",
                        "bridge",
                        "runtime",
                        "synthetic",
                    )
                },
                sort_keys=True,
            )
        )
        for episode in run["episodes"]:
            score, success = episode["score"], episode["success"]
            if (
                type(success) is not bool
                or type(score) not in (int, float)
                or not 0 <= score <= 1
            ):
                raise ValueError(
                    "suite episodes require bool success and finite 0..1 scores"
                )
        indexed[key] = run
    if set(indexed) != set(expected) or len(identities) != 1:
        raise ValueError(
            "suite is incomplete or mixes suites, model versions, sources or synthetic results"
        )
    cells = []
    for cell in specification["cells"]:
        episodes = [
            e
            for name in cell["configs"]
            for e in indexed[(name, cell["benchmark_seed"])]["episodes"]
        ]
        if len(episodes) != cell["episodes"]:
            raise ValueError(
                "base/random halves do not complete an official reporting cell"
            )
        cells.append(
            {
                **cell,
                "success_rate": sum(e["success"] for e in episodes) / len(episodes),
                "score": sum(e["score"] for e in episodes) / len(episodes),
            }
        )
    dimensions = {
        d: {
            "cells": len(group),
            "success_rate": sum(c["success_rate"] for c in group) / len(group),
            "score": sum(c["score"] for c in group) / len(group),
        }
        for d in sorted({c["dimension"] for c in cells})
        if (group := [c for c in cells if c["dimension"] == d])
    }
    identity = json.loads(next(iter(identities)))
    return {
        **identity,
        "status": "completed",
        "scope": "synthetic_protocol_fixture"
        if identity["synthetic"]
        else "official_full_suite",
        "episodes": specification["episodes"],
        "cell_count": len(cells),
        "cells": cells,
        "dimensions": dimensions,
        "success_rate": sum(c["success_rate"] for c in cells) / len(cells),
        "score": sum(c["score"] for c in cells) / len(cells),
        "score_unit": "0..1",
    }


def _plan_hash(plan: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            {k: v for k, v in plan.items() if k != "plan_sha256"},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def make_plan(
    config: RunConfig, *, suite_id: str, policy_factory: str, chunk_size=1
) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", suite_id):
        raise ValueError("suite_id must name one specific evaluation")
    if (
        config.synthetic
        or not policy_factory
        or config.model_reference == "lia/deterministic-hold-v1"
    ):
        raise ValueError(
            "full-suite evaluation requires an external policy factory and explicit model version"
        )
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    config = config.resolved()
    from .runtime import runtime_support

    unsupported = {
        task["name"]: reason
        for task in inventory(config.source_root)["tasks"]
        if (reason := runtime_support(config.runtime_profile, task))
    }
    if unsupported:
        raise ValueError(
            f"runtime cannot execute the complete official suite: {unsupported}"
        )
    directory = Path(config.output_root) / suite_id
    specification = protocol(config.source_root)
    plan = {
        "schema_version": 1,
        "suite_id": suite_id,
        "model_reference": config.model_reference,
        "source": source_identity(config.source_root),
        "bridge": bridge_identity(),
        "protocol": specification,
        "policy_factory": policy_factory,
        "chunk_size": chunk_size,
        "jobs": [],
    }
    for job in specification["jobs"]:
        selected = tuple(range(job["episodes"]))
        if (
            len(layouts(config.source_root, job["task"], job["benchmark_seed"]))
            < job["episodes"]
        ):
            raise ValueError(f"official saved-layout assets are incomplete for {job}")
        run_config = replace(
            config,
            task=job["task"],
            benchmark_seed=job["benchmark_seed"],
            layout_ids=selected,
            run_id=f"{suite_id}-s{job['benchmark_seed']}-{job['task']}",
            output_root=str(directory / "runs"),
        )
        plan["jobs"].append({"config": asdict(run_config)})
    plan["plan_sha256"] = _plan_hash(plan)
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "plan.json"
    atomic_json(path, plan)
    return path


def _load_plan(path: Path) -> dict:
    plan = read_json(path)
    if plan.get("schema_version") != 1 or plan.get("plan_sha256") != _plan_hash(plan):
        raise ValueError("suite plan was changed after creation")
    root = plan["jobs"][0]["config"]["source_root"]
    if (
        source_identity(root) != plan["source"]
        or bridge_identity() != plan["bridge"]
        or protocol(root) != plan["protocol"]
    ):
        raise ValueError("suite source or official protocol differs from its plan")
    return plan


def summarize_plan(path: str | Path) -> Path:
    from .artifacts import validate_run

    path = Path(path).resolve()
    plan = _load_plan(path)
    runs = []
    for job in plan["jobs"]:
        config = RunConfig(**job["config"])
        directory = Path(config.output_root) / config.run_id
        manifest = read_json(directory / "manifest.json")
        if manifest.get("suite") != {
            "suite_id": plan["suite_id"],
            "plan_sha256": plan["plan_sha256"],
        }:
            raise ValueError("run belongs to a different suite plan")
        if (
            manifest["run_id"] != config.run_id
            or manifest["model_reference"] != plan["model_reference"]
            or manifest["source"] != plan["source"]
        ):
            raise ValueError(
                "run identity or model/source version differs from the suite plan"
            )
        if manifest["bridge"] != plan["bridge"]:
            raise ValueError("adapter or Inspect version differs from the suite plan")
        if manifest["requested_layout_ids"] != list(config.layout_ids):
            raise ValueError("run layout selection differs from the suite plan")
        result = validate_run(directory)
        runs.append(
            {
                **result,
                "suite_id": plan["suite_id"],
                "source": manifest["source"],
                "task": manifest["task"],
                "benchmark_seed": manifest["benchmark_seed"],
            }
        )
    result = aggregate_cells(plan["protocol"], runs)
    output = path.parent / "full-suite-results.json"
    atomic_json(output, {**result, "plan_sha256": plan["plan_sha256"]})
    return output


def run_plan(path: str | Path) -> Path:
    from .artifacts import validate_run
    from .runner import run

    path = Path(path).resolve()
    plan = _load_plan(path)
    identity = {"suite_id": plan["suite_id"], "plan_sha256": plan["plan_sha256"]}
    for job in plan["jobs"]:
        config = RunConfig(**job["config"])
        directory = Path(config.output_root) / config.run_id
        if directory.exists():
            manifest = read_json(directory / "manifest.json")
            if manifest.get("suite") != identity:
                raise ValueError("existing run belongs to another suite")
            validate_run(directory)
        else:
            run(
                config,
                policy_factory=plan["policy_factory"],
                chunk_size=plan["chunk_size"],
                suite_identity=identity,
            )
    return summarize_plan(path)

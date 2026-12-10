"""Public commands for CPU checks, official runtime preparation and headless eval."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from .artifacts import validate_run
from .configuration import RunConfig
from .benchmark import inventory
from .runtime import prepare_source
from lia_workbench.record.storage import atomic_json


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="RoboDojo × Inspect, without Workbench services"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inv = commands.add_parser(
        "inventory",
        help="resolve all official configurations and protocol counts on CPU",
    )
    inv.add_argument("--source", default="third_party/robodojo")
    inv.add_argument("--output")
    preflight = commands.add_parser(
        "preflight",
        help="verify all real saved-layout IDs against official SeedManager on CPU",
    )
    preflight.add_argument("--source", default=".runtime/robodojo/source")
    preflight.add_argument(
        "--output", default="outputs/robodojo/setup/layout-preflight.json"
    )
    prep = commands.add_parser(
        "prepare", help="export exact pins and apply the environment-only seam"
    )
    prep.add_argument("--checkout", default="third_party/robodojo")
    prep.add_argument("--destination", default=".runtime/robodojo/source")
    prep.add_argument("--assets", default=".runtime/robodojo/asset-repo/Assets")
    prep.add_argument(
        "--patch", default="data/benchmarks/robodojo/environment-only.patch"
    )
    prep.add_argument(
        "--runtime-profile", choices=("official51", "isaac61"), default="official51"
    )
    asset_prep = commands.add_parser(
        "prepare-assets",
        help="materialize official robot path templates and verify generated configs",
    )
    asset_prep.add_argument("--source", default=".runtime/robodojo/source")
    evaluation = commands.add_parser(
        "eval", help="run Inspect Policy → Controller → Approver → native simulation"
    )
    evaluation.add_argument("--config", default="data/benchmarks/robodojo/hold.yaml")
    evaluation.add_argument("--task")
    evaluation.add_argument("--benchmark-seed", type=int)
    evaluation.add_argument("--layout-ids", type=int, nargs="+")
    evaluation.add_argument("--run-id")
    evaluation.add_argument(
        "--policy-factory",
        help="external module:function accepting (EmbodimentInfo, RunConfig)",
    )
    evaluation.add_argument("--model-reference")
    evaluation.add_argument("--chunk-size", type=int, default=1)
    evaluation.add_argument(
        "--synthetic",
        action="store_true",
        help="explicit CPU fixture; never a simulation result",
    )
    check = commands.add_parser(
        "verify", help="strictly reconcile native artifacts and saved TrialRecords"
    )
    check.add_argument("run_dir")
    trace = commands.add_parser(
        "trace", help="compare direct native actions to an Inspect fixed-action trace"
    )
    trace.add_argument("--config", default="data/benchmarks/robodojo/hold.yaml")
    trace.add_argument("--steps", type=int, default=6)
    suite = commands.add_parser(
        "suite", help="create/run/summarize one explicit official full-suite plan"
    )
    suite.add_argument("operation", choices=["plan", "run", "summarize"])
    suite.add_argument("--plan")
    suite.add_argument("--config", default="data/benchmarks/robodojo/hold.yaml")
    suite.add_argument("--suite-id")
    suite.add_argument("--policy-factory")
    suite.add_argument("--model-reference")
    suite.add_argument("--chunk-size", type=int, default=1)
    assets = commands.add_parser(
        "assets", help="index Assets/ only and download pinned files through hf"
    )
    assets.add_argument("--index", default=".runtime/robodojo/assets-index.json")
    assets.add_argument("--destination", default=".runtime/robodojo/asset-repo")
    assets.add_argument("--include", action="append")
    assets.add_argument("--dry-run", action="store_true")
    assets.add_argument(
        "--verify-only",
        action="store_true",
        help="verify local hashes without downloading",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            result = inventory(args.source)
            if args.output:
                atomic_json(Path(args.output), result)
            print(json.dumps(result, indent=2))
        elif args.command == "preflight":
            from .preflight import check_layouts

            result = check_layouts(args.source)
            atomic_json(Path(args.output), result)
            print(
                json.dumps({k: v for k, v in result.items() if k != "jobs"}, indent=2)
            )
        elif args.command == "prepare":
            result = prepare_source(
                Path(args.checkout),
                Path(args.destination),
                Path(args.patch),
                Path(args.assets),
                runtime_profile=args.runtime_profile,
            )
            print(json.dumps(result, indent=2))
        elif args.command == "prepare-assets":
            from .assets import robot_configurations

            print(
                json.dumps(
                    robot_configurations(Path(args.source), write=True), indent=2
                )
            )
        elif args.command == "verify":
            result = validate_run(args.run_dir)
            atomic_json(Path(args.run_dir) / "normalized-results.json", result)
            print(json.dumps(result, indent=2))
        elif args.command == "eval":
            from .runner import run

            config = RunConfig.load(
                args.config,
                task=args.task,
                benchmark_seed=args.benchmark_seed,
                layout_ids=args.layout_ids,
                run_id=args.run_id,
                model_reference=args.model_reference,
            )
            if args.synthetic:
                config = replace(config, synthetic=True, worker_python=sys.executable)
            print(
                run(
                    config,
                    policy_factory=args.policy_factory,
                    chunk_size=args.chunk_size,
                )
            )
        elif args.command == "trace":
            from lia_robodojo.replay import compare_trace

            print(compare_trace(RunConfig.load(args.config), steps=args.steps))
        elif args.command == "assets":
            from .assets import download_assets, index_assets, verify_assets

            if not Path(args.index).exists():
                index_assets(Path(args.index))
            result = (
                verify_assets(
                    Path(args.index),
                    Path(args.destination),
                    patterns=args.include or ["Assets/*"],
                )
                if args.verify_only
                else download_assets(
                    Path(args.index),
                    Path(args.destination),
                    patterns=args.include or ["Assets/*"],
                    dry_run=args.dry_run,
                )
            )
            print(
                json.dumps({k: v for k, v in result.items() if k != "paths"}, indent=2)
            )
        elif args.command == "suite":
            from .suite import make_plan, run_plan, summarize_plan

            if args.operation == "plan":
                if (
                    not args.suite_id
                    or not args.policy_factory
                    or not args.model_reference
                ):
                    raise ValueError(
                        "suite plan needs --suite-id, --policy-factory and --model-reference"
                    )
                print(
                    make_plan(
                        RunConfig.load(
                            args.config, model_reference=args.model_reference
                        ),
                        suite_id=args.suite_id,
                        policy_factory=args.policy_factory,
                        chunk_size=args.chunk_size,
                    )
                )
            else:
                if not args.plan:
                    raise ValueError("suite run/summarize needs one explicit --plan")
                print(
                    (run_plan if args.operation == "run" else summarize_plan)(args.plan)
                )
        return 0
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

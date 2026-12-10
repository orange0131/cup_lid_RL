"""Observe the native layout validator without changing its checks or physics."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import traceback

from lia_robodojo.configuration import RunConfig
from lia_robodojo.native import NativeBackend
from lia_workbench.record.storage import atomic_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="data/benchmarks/robodojo/hold-isaac61.yaml")
parser.add_argument("--task", required=True)
parser.add_argument("--layout", type=int, default=0)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
output = args.output.resolve()
config = RunConfig.load(args.config, task=args.task).resolved()
report = {
    "scope": "native_layout_validation_diagnostic",
    "task": args.task,
    "layout_id": args.layout,
    "synthetic": False,
    "benchmark_seed": config.benchmark_seed,
    "checks": [],
}


def tracer(frame, event, arg):
    if (
        frame.f_code.co_name != "check_layout_stability"
        or not frame.f_code.co_filename.endswith("/layout_manager.py")
    ):
        return None
    if event == "call":
        entry = {
            "entry_success": list(frame.f_locals["env"].success),
            "layout_valid": list(frame.f_locals["self"].layout_valid),
        }
        report["checks"].append(entry)

        def local(frame, event, arg):
            if event == "return":
                data = frame.f_locals
                manager = data["self"]
                entry.update(
                    native_return=arg,
                    unstable_actors=data["unstable"],
                    first_pose={
                        str(i): {
                            name: [p.tolist(), q.tolist()]
                            for name, (p, q) in poses.items()
                        }
                        for i, poses in enumerate(data["first_pose"])
                    },
                    last_pose={
                        str(i): {
                            name: [p.tolist(), q.tolist()]
                            for name, history in poses.items()
                            if history
                            for p, q in [history[-1]]
                        }
                        for i, poses in enumerate(data["history_pose"])
                    },
                )
                atomic_json(output / "diagnostic.json", report)
            return local

        return local
    return None


backend = None
failed = False
try:
    sys.settrace(tracer)
    backend = NativeBackend(
        replace(config, run_id="layout-diagnostic"),
        output / "native",
        defer_initialize=True,
    )
    backend.initialize()
    backend.reset(args.layout, None)
    report["status"] = "reset_passed"
except BaseException as error:
    failed = True
    report.update(
        status="reset_failed", error_type=type(error).__name__, error=str(error)
    )
    traceback.print_exc()
finally:
    sys.settrace(None)
    atomic_json(output / "diagnostic.json", report)
    if backend is not None:
        backend.close(exit_code=int(failed))
raise SystemExit(int(failed))

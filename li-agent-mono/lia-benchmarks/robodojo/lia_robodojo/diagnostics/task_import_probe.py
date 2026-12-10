"""Load every official task class inside pinned Kit without instantiating a scene."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
source, output = args.source.resolve(), args.output.resolve()
sys.argv = [sys.argv[0]]
sys.path[:0] = [str(source), str(source / "XPolicyLab")]

from lia_robodojo.runtime import source_identity
from lia_robodojo.runtime import check_source_profile, verify_installation

identity = source_identity(source)
profile = identity.get("runtime_profile", "official51")
check_source_profile(profile, identity)
verify_installation(profile, source)

import isaacsim
from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "hide_ui": True,
        "create_new_stage": False,
        "limit_cpu_threads": 32,
    },
    experience=str(
        (
            Path(isaacsim.__file__).parent / "apps/isaacsim.exp.base.python.kit"
            if profile == "isaac61"
            else source
            / "third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit"
        )
    ),
)
try:
    # The minimal headless experience omits this official extension. Loading
    # its Python API does not construct cameras or request a scene.
    from isaacsim.core.utils.extensions import enable_extension

    for extension in ("isaacsim.sensors.camera", "isaacsim.replicator.behavior"):
        enable_extension(extension)
    import numpy
    import torch
    import warp
    from lia_robodojo.benchmark import inventory
    from lia_robodojo.runtime import source_identity
    from lia_workbench.record.storage import atomic_json
    from src.eval_client.eval_env import create_eval_env
    from task.RoboDojo.task_registry import load_task_class
    from env.environment.task_env import TaskEnv

    result = {
        "status": "running",
        "scope": "native_task_import_probe",
        "simulated_episodes": 0,
        "instantiated_tasks": 0,
        "create_new_stage_requested": False,
        "source": source_identity(source),
        "python": platform.python_version(),
        "isaacsim": importlib.metadata.version("isaacsim"),
        "runtime_profile": profile,
        "effective_versions": {
            "torch": torch.__version__,
            "numpy": numpy.__version__,
            "warp": warp.__version__,
        },
        "environment_factory": f"{create_eval_env.__module__}.{create_eval_env.__name__}",
        "tasks": [],
    }
    for config in inventory(source)["tasks"]:
        entry = {
            "name": config["name"],
            "physics_sections": config["physics_sections"],
            "support_robots": [
                robot["robot_name"]
                for robot in config["robots"]
                if robot.get("type", "target") != "target"
            ],
        }
        try:
            name, task_class = load_task_class(config["name"])
            if name != config["name"] or not issubclass(task_class, TaskEnv):
                raise ValueError("native registry resolved an unexpected task class")
            # take_action / is_episode_end belong to create_eval_env's dynamic
            # subclass, not the registry's task class; do not instantiate it.
            for method in ("reset", "step", "run_reward", "gen_instruction"):
                if not callable(getattr(task_class, method, None)):
                    raise ValueError(f"task class lacks native method {method}")
            entry.update(
                status="passed",
                module=task_class.__module__,
                class_name=task_class.__name__,
            )
        except Exception as exc:
            entry.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            traceback.print_exc()
        result["tasks"].append(entry)
        atomic_json(output, result)
    failures = [entry for entry in result["tasks"] if entry["status"] != "passed"]
    result.update(
        status="failed" if failures else "passed",
        loaded_tasks=len(result["tasks"]) - len(failures),
        failed_tasks=len(failures),
    )
    atomic_json(output, result)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "tasks"}, indent=2
        ),
        flush=True,
    )
    if failures:
        raise RuntimeError(f"{len(failures)} official task imports failed")
except BaseException:
    # Default Kit shutdown can overwrite failure with exit 0.
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
app.close()

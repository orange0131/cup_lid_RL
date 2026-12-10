"""Official task configurations, layouts and embodiment facts without Isaac imports."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

from omegaconf import OmegaConf
import yaml

from .configuration import UPSTREAM_COMMIT, file_hash
from .contracts import CAMERAS, STATE_SHAPES
from .runtime import PROFILES, check_source_profile, runtime_support, source_identity


def _official_modules(root: Path):
    """One official source root per process; the native worker has its own process."""
    existing = sys.modules.get("env.global_configs")
    if existing is not None and Path(existing.ROOT_DIR).resolve() != root:
        raise ValueError("cannot load different RoboDojo revisions in the same process")
    sys.path.insert(0, str(root)) if str(root) not in sys.path else None
    from utils.pipeline_utils import process_config, process_randomization
    from task.RoboDojo.task_registry import task_config_path

    return process_config, process_randomization, task_config_path


def resolve_native(root: str | Path, task: str, seed: int = 0):
    root = Path(root).resolve()
    process_config, process_randomization, task_config_path = _official_modules(root)
    load = lambda path: yaml.safe_load(path.read_text()) or {}
    eval_cfg = load(root / "env_cfg/arx_x5.yml")
    eval_cfg.update(
        task_name=task,
        num_envs=1,
        device_id=0,
        eval_batch=False,
        policy_name="lia_inspect",
        additional_info="",
        seed=seed,
        physx_monitor_enabled=False,
    )
    parts = {
        key: load(root / "env_cfg" / key / f"{eval_cfg['config'][key]}.yml")
        for key in ("sim", "scene", "camera", "robot")
    }
    parts.update(
        task_env=load(task_config_path(root / "task/RoboDojo/config", task)),
        eval_cfg=eval_cfg,
        deploy_cfg={},
    )
    eval_cfg["physx_monitor_enabled"] = bool(parts["task_env"].get("Articulation"))
    config = OmegaConf.create(parts)
    config.sim.scene.num_envs = 1
    config = process_randomization(config)
    config, episodes = process_config(config, task_name=task)
    config.eval_cfg.eval_num = episodes
    config.camera.default_frequency = config.eval_cfg.observation.collect_freq
    # Official main.py sets the construction seed before create_eval_env.
    # Benchmark seed selects the saved-layout directory; reset supplies its ID.
    config.sim.seed = [0]
    return config


def _task_inventory(root: Path):
    spec = importlib.util.spec_from_file_location(
        "robodojo_inventory", root / "scripts/internal/task_inventory.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(root)) if str(root) not in sys.path else None
    spec.loader.exec_module(module)
    return module, module.build_inventory()


def _task_record(root: Path, item: dict, config) -> dict:
    tree = ast.parse((root / item["module"]).read_text())
    limits = [
        node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Attribute) and t.attr == "step_lim" for t in node.targets
        )
        and isinstance(node.value, ast.Constant)
    ]
    if len(limits) != 1 or type(limits[0]) is not int:
        raise ValueError(f"cannot resolve native step limit for {item['name']}")
    robots = OmegaConf.to_container(config.robot.robots, resolve=True)
    target = [r for r in robots if r.get("type", "target") == "target"]
    record = {
        **item,
        "step_limit": limits[0],
        "episodes_per_seed": config.eval_cfg.eval_num,
        "robots": robots,
        "joint_supported": len(target) == 2
        and all(r["robot_name"] == "x5" for r in target),
        "ee_supported": False,
        "physics_sections": sorted(
            set(config.task_env) & {"Articulation", "Garment", "Fluid"}
        ),
        "partial_score": any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name == "get_score"
            for n in ast.walk(tree)
        ),
    }
    record["runtime_support"] = {
        profile: {
            "supported": runtime_support(profile, record) is None,
            "reason": runtime_support(profile, record),
        }
        for profile in PROFILES
    }
    return record


def inventory(root: str | Path) -> dict:
    root = Path(root).resolve()
    module, result = _task_inventory(root)
    tasks = [
        _task_record(root, item, resolve_native(root, item["name"]))
        for item in result["tasks"]
        if item["runnable"]
    ]
    totals = sum(t["episodes_per_seed"] for t in tasks)
    return {
        "upstream_commit": UPSTREAM_COMMIT,
        "tasks": tasks,
        "counts": result["counts"],
        "dimensions": {
            d: sum(t["dimension"] == d for t in tasks) for d in module.DIMENSION_TASKS
        },
        "seeds": [0, 1, 2],
        "episodes_per_seed": totals,
        "full_suite_episodes": totals * 3,
        "paired_cells": len([t for t in tasks if t["variant"] == "standard"]) * 3,
    }


def layouts(root: str | Path, task: str, seed: int) -> list[dict]:
    directory = Path(root) / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed)
    pattern = re.compile(rf"{re.escape(task)}_\d+\.json")
    paths = sorted(
        (p for p in directory.iterdir() if pattern.fullmatch(p.name)),
        key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
    )
    # Native SeedManager enumerates sorted files; ID is not the filename suffix.
    return [
        {
            "layout_id": index,
            "path": str(path.resolve()),
            "sha256": file_hash(path),
            "filename": path.name,
        }
        for index, path in enumerate(paths)
    ]


def asset_joint_bounds(root: str | Path) -> tuple[list[float], list[float]]:
    robot_dir = Path(root) / "Assets/Robots/x5"
    config = yaml.safe_load((robot_dir / "robot_config.yml").read_text())
    robot = ET.parse(robot_dir / config["urdf_path"]).getroot()
    limits = {}
    for joint in robot.findall("joint"):
        bound = joint.find("limit")
        if bound is not None and "lower" in bound.attrib and "upper" in bound.attrib:
            limits[joint.attrib["name"]] = (
                float(bound.attrib["lower"]),
                float(bound.attrib["upper"]),
            )
    names = config["arm_joints_name"]
    if len(names) != 6 or any(n not in limits for n in names):
        raise ValueError("official X5 URDF must define six finite arm joint limits")
    low = [limits[n][0] for n in names] + [0.0]
    high = [limits[n][1] for n in names] + [1.0]
    from .contracts import validate_bounds

    validate_bounds(low * 2, high * 2)
    return low * 2, high * 2


def describe_native(root: str | Path, task: str, runtime_profile="official51") -> dict:
    root = Path(root).resolve()
    identity = source_identity(root)
    _, index = _task_inventory(root)
    item = next(
        (t for t in index["tasks"] if t["name"] == task and t["runnable"]), None
    )
    if item is None:
        raise ValueError(f"unsupported official RoboDojo configuration: {task}")
    config = resolve_native(root, task)
    record = _task_record(root, item, config)
    if not record["joint_supported"]:
        raise ValueError(f"unsupported official RoboDojo configuration: {task}")
    unsupported = runtime_support(runtime_profile, record)
    if unsupported:
        raise ValueError(f"{task} is unsupported by {runtime_profile}: {unsupported}")
    check_source_profile(runtime_profile, identity)
    low, high = asset_joint_bounds(root)
    # Every camera template in this pin uses the same resolution. Refuse drift.
    tree = ast.parse((root / "env_cfg/camera/template.py").read_text())
    resolutions = {
        tuple(ast.literal_eval(v))
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
        for k, v in zip(node.value.keys, node.value.values)
        if isinstance(k, ast.Constant) and k.value == "resolution"
    }
    if len(resolutions) != 1:
        raise ValueError(
            "RoboDojo camera templates changed; resolve per-camera shapes before adapting"
        )
    width, height = next(iter(resolutions))
    return {
        "low": low,
        "high": high,
        "cameras": {n: [height, width, 3] for n in CAMERAS},
        "state_shapes": {k: list(v) for k, v in STATE_SHAPES.items()},
        "control_hz": float(config.eval_cfg.observation.collect_freq),
        "step_limit": record["step_limit"],
        "task": task,
        "robots": record["robots"],
        "identity": identity,
        "runtime_profile": runtime_profile,
        "synthetic": False,
    }

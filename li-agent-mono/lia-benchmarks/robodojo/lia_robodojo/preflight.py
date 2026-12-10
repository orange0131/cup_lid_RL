"""Compare real saved-layout lookup with the official SeedManager on CPU."""

from pathlib import Path

from .benchmark import layouts, resolve_native
from .runtime import source_identity
from .results import read_json
from .suite import protocol


def check_layouts(root: str | Path) -> dict:
    root = Path(root).resolve()
    specification = protocol(root)
    from env.seed_manager.seed_manager import SeedManager

    rows = []
    for job in specification["jobs"]:
        config = resolve_native(root, job["task"], job["benchmark_seed"])
        manager = SeedManager(config.eval_cfg)
        manager.init_eval()
        index = layouts(root, job["task"], job["benchmark_seed"])
        if len(index) < job["episodes"] or manager.seed_list != list(range(len(index))):
            raise ValueError(f"official saved-layout pool is incomplete: {job}")
        for item in index:
            layout_id = item["layout_id"]
            if Path(manager.seed_info[layout_id]["scene_layout"]).resolve() != Path(
                item["path"]
            ):
                raise ValueError("adapter and official layout index mappings differ")
            if manager.get_seed_scene_info(layout_id) != read_json(Path(item["path"])):
                raise ValueError("official layout metadata cannot be reproduced")
        manager.init_eval(completed_layout_ids=[0], abandoned_layout_ids=[1])
        if (
            0 in manager.seed_list
            or 1 in manager.seed_list
            or manager.get_seed_scene_info(0) != read_json(Path(index[0]["path"]))
        ):
            raise ValueError("native resumed layout IDs were renumbered")
        rows.append(
            {
                **job,
                "available_layouts": len(index),
                "first_layout": index[0],
                "last_layout": index[-1],
                "lookup": "passed",
                "resume_ids": "passed",
            }
        )
    return {
        "status": "passed",
        "scope": "cpu_saved_layout_protocol",
        "source": source_identity(root),
        "jobs": rows,
        "configs": len({j["task"] for j in rows}),
        "saved_layouts": sum(j["available_layouts"] for j in rows),
        "required_episodes": specification["episodes"],
        "cells": specification["cell_count"],
        "simulated_episodes": 0,
    }

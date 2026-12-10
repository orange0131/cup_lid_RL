"""Scenes identify native saved layouts; Inspect derived seeds remain separate."""

from inspect_robots import Scene, Target, Task
from inspect_robots.registry import task

from .configuration import RunConfig
from .benchmark import layouts
from .runtime import source_identity
from .benchmark import describe_native
from .scoring import NativePartialScore, NativeSuccess
from .synthetic import synthetic_description


def make_task(config: RunConfig) -> Task:
    description = (
        synthetic_description()
        if config.synthetic
        else describe_native(config.source_root, config.task, config.runtime_profile)
    )
    if config.synthetic:
        selected = {i: {"layout_id": i, "synthetic": True} for i in config.layout_ids}
    else:
        index = layouts(config.source_root, config.task, config.benchmark_seed)
        selected = {i: index[i] for i in config.layout_ids if i < len(index)}
        if len(selected) != len(config.layout_ids):
            raise ValueError(
                "requested layout IDs are missing from the official asset revision"
            )
    scenes = []
    for layout_id in config.layout_ids:
        metadata = {
            "layout_id": layout_id,
            "benchmark_seed": config.benchmark_seed,
            "task": config.task,
            "layout": selected[layout_id],
            "source": description["identity"],
        }
        scenes.append(
            Scene(
                f"{config.task}-seed{config.benchmark_seed}-layout{layout_id}",
                "Execute the native RoboDojo instruction returned by reset.",
                Target(
                    "robodojo_native",
                    {
                        "layout_id": layout_id,
                        "task": config.task,
                        "benchmark_seed": config.benchmark_seed,
                    },
                ),
                setup="robodojo_saved_layout",
                init_seed=layout_id,
                metadata=metadata,
            )
        )
    return Task(
        "robodojo/" + config.task,
        scenes,
        [NativePartialScore(), NativeSuccess()],
        max_steps=description["step_limit"],
    )


@task("robodojo")
def robodojo(config: str = "data/benchmarks/robodojo/hold.yaml"):
    return make_task(RunConfig.load(config))

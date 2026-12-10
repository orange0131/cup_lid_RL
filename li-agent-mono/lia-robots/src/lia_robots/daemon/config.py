"""Resolve client-side instance files into values that can cross the management connection."""

from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

from omegaconf import OmegaConf

from .launch import LaunchSpec

ROBOT_TYPES = frozenset(
    {"franka_wuji", "franka_sharpa", "franka_lsharpa_rg20", "lia_mock"}
)


@dataclass(frozen=True)
class RobotInstance:
    robot_type: str
    config_file: str | None = None
    overrides: dict = field(default_factory=dict)
    scene_reset: bool = False
    launch: LaunchSpec | None = None

    def __post_init__(self):
        if self.robot_type not in ROBOT_TYPES:
            raise ValueError(f"unsupported robot_type: {self.robot_type}")
        if not isinstance(self.overrides, dict) or type(self.scene_reset) is not bool:
            raise ValueError(
                "overrides must be a mapping and scene_reset must be a boolean"
            )
        if "setup" in self.overrides:
            raise ValueError("configure scene_reset instead of passing setup")
        if self.launch is not None and not isinstance(self.launch, LaunchSpec):
            raise ValueError("launch must be a LaunchSpec")

    def resolved(self, instance_name):
        if not isinstance(instance_name, str) or not instance_name:
            raise ValueError("robots must contain named instances")
        if self.robot_type == "lia_mock":
            if self.config_file or self.scene_reset:
                raise ValueError(
                    "mock uses constructor overrides, without an instance file or scene hook"
                )
            from inspect import signature
            from ..robots.mock import MockEmbodiment

            signature(MockEmbodiment).bind(**self.overrides)
            return self
        module = import_module(f"lia_robots.robots.{self.robot_type}")
        config = module.config(self.config_file, **self.overrides)
        values = OmegaConf.to_container(OmegaConf.structured(config), resolve=True)
        return RobotInstance(
            self.robot_type,
            overrides=values,
            scene_reset=self.scene_reset,
            launch=self.launch,
        )

    def payload(self):
        if self.config_file:
            raise ValueError("resolve instance files before sending configuration")
        values = dict(
            robot_type=self.robot_type,
            overrides=self.overrides,
            scene_reset=self.scene_reset,
        )
        if self.launch is not None:
            values["launch"] = self.launch.payload()
        return values


def load_instances(path, selected=None):
    path = Path(path).resolve()
    config = OmegaConf.load(path)
    if (
        not OmegaConf.is_dict(config)
        or set(config) - {"robots", "launches"}
        or not OmegaConf.is_dict(config.get("robots"))
    ):
        raise ValueError("robotd configuration must contain a robots mapping")
    launches = config.get("launches", {})
    if not isinstance(launches, dict) and not OmegaConf.is_dict(launches):
        raise ValueError("launches must be a mapping")
    names = list(config["robots"]) if selected is None else selected.split(",")
    if (
        not names
        or len(set(names)) != len(names)
        or any(name not in config["robots"] for name in names)
    ):
        raise ValueError("--robots must name distinct configured instances")
    result = {}
    for name in names:
        entry = OmegaConf.to_container(config["robots"][name], resolve=True)
        if not isinstance(entry, dict) or set(entry) - {
            "config",
            "robot_type",
            "overrides",
            "scene_reset",
            "launch",
        }:
            raise ValueError(f"invalid instance entry: {name}")
        launch = None
        if "launch" in entry:
            key = entry["launch"]
            if not isinstance(key, str) or key not in launches:
                raise ValueError(f"unknown launch for {name}: {key}")
            values = OmegaConf.to_container(launches[key], resolve=True)
            if not isinstance(values, dict):
                raise ValueError(f"invalid launch: {key}")
            launch = LaunchSpec(**values)
            launch = LaunchSpec(
                **{
                    **launch.payload(),
                    "cwd": str((path.parent / (launch.cwd or ".")).resolve()),
                }
            )
        filename = entry.get("config")
        if filename:
            filename = str((path.parent / filename).resolve())
            instance = OmegaConf.load(filename)
            robot_type = instance.robot_type
            if entry.get("robot_type", robot_type) != robot_type:
                raise ValueError(f"instance type in {filename} does not match {name!r}")
        else:
            robot_type = entry.get("robot_type")
        result[name] = RobotInstance(
            robot_type,
            filename,
            entry.get("overrides", {}),
            entry.get("scene_reset", False),
            launch,
        ).resolved(name)
    return result


def instances_from_payload(payload):
    if not isinstance(payload, dict) or not payload:
        raise ValueError("robots must be a non-empty mapping")
    instances = {}
    for name, values in payload.items():
        required = {"robot_type", "overrides", "scene_reset"}
        if (
            not isinstance(values, dict)
            or not required <= set(values)
            or set(values) - required - {"launch"}
        ):
            raise ValueError("invalid resolved instance configuration")
        values = dict(values)
        if "launch" in values:
            if not isinstance(values["launch"], dict):
                raise ValueError("invalid launch configuration")
            values["launch"] = LaunchSpec(**values["launch"])
        instances[name] = RobotInstance(**values).resolved(name)
    return instances

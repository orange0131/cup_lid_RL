"""Discover simulated-device integrations independently of world scenes."""

from importlib import import_module
from importlib.metadata import entry_points
from pathlib import Path

import yaml


_BUILTINS = ("franka_lsharpa_rg20", "franka_sharpa", "franka_wuji")


def robot_module(name):
    """The lia_robots module of a built-in robot: its `config()` loader and its embodiment factory `name`."""
    return import_module("lia_robots.robots." + name)


def load_robot_model(name):
    return import_module("lia_sim.robots." + name).load_model()


def load_device_protocol(name, model):
    return import_module("lia_sim.robots." + name).FrankaBackend.device_protocol(model)


def create_robot_backend(config_file, runtime, output):
    name = yaml.safe_load(Path(config_file).read_text()).get("robot_type")
    if name in _BUILTINS:
        factory = import_module("lia_sim.robots." + name).FrankaBackend
    else:
        candidates = tuple(entry_points(group="lia_sim.robot_backends", name=name))
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one simulated device backend for {name!r}, found {len(candidates)}"
            )
        factory = candidates[0].load()
    return factory(config_file, runtime, output)

"""Simulator control and assets; importing this package never starts Isaac or ROS."""

from .config import SimulatorConfig, load_sim_config

__all__ = ["SimulatorConfig", "load_sim_config"]

"""Structured simulator runtime configuration, independent of robot assembly."""

from dataclasses import dataclass, field
from importlib.resources import files
import math
import re

from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf


@dataclass
class SimulatorConfig:
    scene: str = "lemon_tabletop"
    robot_configs: list[str] = field(default_factory=list)
    headless: bool = False
    cameras: bool = True
    seed: int = 0
    physics_hz: int = 120
    physics_device: str = "cpu"
    camera_hz: float = 30.0
    duration_s: float = 0.0
    output: str = "logs/lia-sim/run"
    startup_timeout_s: float = 60.0

    def validate(self):
        if not re.fullmatch(r"cpu|cuda:[0-9]+", self.physics_device):
            raise ValueError("physics_device must be cpu or cuda:<index>")
        if not 30 <= self.physics_hz <= 1000:
            raise ValueError("physics_hz must be in [30, 1000]")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        if (
            not math.isfinite(self.camera_hz)
            or not 0 < self.camera_hz <= self.physics_hz
        ):
            raise ValueError("camera_hz must be positive and at most physics_hz")
        if not math.isfinite(self.duration_s) or self.duration_s < 0:
            raise ValueError("duration_s must be finite and nonnegative")
        if not math.isfinite(self.startup_timeout_s) or self.startup_timeout_s <= 0:
            raise ValueError("startup_timeout_s must be finite and positive")
        if not self.output.strip():
            raise ValueError("output must be nonempty")


def load_sim_config(*, config_file=None, overrides=None) -> SimulatorConfig:
    ConfigStore.instance().store(name="lia_sim_runtime", node=SimulatorConfig)
    try:
        config = OmegaConf.merge(
            OmegaConf.structured(SimulatorConfig),
            OmegaConf.load(files("lia_sim").joinpath("conf/isaac.yaml")),
        )
        if config_file is not None:
            config = OmegaConf.merge(config, OmegaConf.load(config_file))
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides or []))
        result = OmegaConf.to_object(config)
        result.validate()
        return result
    except Exception as error:
        raise ValueError(f"invalid simulator config: {error}") from error

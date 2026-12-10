"""Fixed left Sharpa/right G20 assembly resources."""

from importlib.resources import files
from pathlib import Path

from ..dual_franka.assets import load_model as _load_model

CONFIG = Path(str(files("lia_sim").joinpath("conf/franka_lsharpa_rg20.json")))


def load_model():
    return _load_model(CONFIG, independent_count=52, mimic_count=5)

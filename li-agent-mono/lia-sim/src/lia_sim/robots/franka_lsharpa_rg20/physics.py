"""Compatibility entrypoints for the fixed left Sharpa/right G20 model."""

from ..dual_franka.physics import populate
from ..dual_franka.physics import prepare as _prepare
from .assets import load_model


def prepare(output, runtime):
    return _prepare(output, runtime, load_model())

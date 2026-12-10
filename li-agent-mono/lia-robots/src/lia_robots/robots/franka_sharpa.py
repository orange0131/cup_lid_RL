"""Dual FR3v2 with a Sharpa Wave hand on each arm."""

from .devices import sharpa
from .dual_franka import DualFrankaConfig, dual_franka, load_config, position_hand

HANDS = {
    "left_hand": {
        "state_topic": "/sharpa/left/joint_states",
        "command_topic": "/sharpa/left/command",
    },
    "right_hand": {
        "state_topic": "/sharpa/right/joint_states",
        "command_topic": "/sharpa/right/command",
    },
}


def config(config_file: str | None = None, **overrides) -> DualFrankaConfig:
    return load_config("franka_sharpa", HANDS, config_file, overrides)


def franka_sharpa(config_file: str | None = None, *, setup=None, **overrides):
    return dual_franka(
        config(config_file, **overrides),
        position_hand(sharpa("left")),
        position_hand(sharpa("right")),
        setup=setup,
    )

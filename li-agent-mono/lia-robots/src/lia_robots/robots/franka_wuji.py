"""Dual FR3v2 with a Wuji Hand 2 on each arm."""

from .devices import wuji
from .dual_franka import DualFrankaConfig, dual_franka, load_config, position_hand

HANDS = {
    "left_hand": {
        "state_topic": "/wuji/left/joint_states",
        "command_topic": "/wuji/left/command",
    },
    "right_hand": {
        "state_topic": "/wuji/right/joint_states",
        "command_topic": "/wuji/right/command",
    },
}


def config(config_file: str | None = None, **overrides) -> DualFrankaConfig:
    return load_config("franka_wuji", HANDS, config_file, overrides)


def franka_wuji(config_file: str | None = None, *, setup=None, **overrides):
    return dual_franka(
        config(config_file, **overrides),
        position_hand(wuji("left")),
        position_hand(wuji("right")),
        setup=setup,
    )

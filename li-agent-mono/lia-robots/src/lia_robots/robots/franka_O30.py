"""Configuration for dual FR3v2 arms with two O30 hands; no embodiment factory yet."""

from .dual_franka import DualFrankaConfig, load_config

HANDS = {
    "left_hand": {
        "state_topic": "/cb_left_hand_state",
        "command_topic": "/cb_left_hand_control_cmd",
    },
    "right_hand": {
        "state_topic": "/cb_right_hand_state",
        "command_topic": "/cb_right_hand_control_cmd",
    },
}


def config(config_file: str | None = None, **overrides) -> DualFrankaConfig:
    """Load device configuration without connecting hardware or constructing a model."""
    return load_config("franka_O30", HANDS, config_file, overrides)

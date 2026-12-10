"""Dual FR3v2 with a Sharpa Wave on the left arm and a LinkerHand G20 on the right."""

from types import SimpleNamespace

import numpy as np

from .devices import G20Slots, G20_WIRE, sharpa
from .dual_franka import (
    DualFrankaConfig,
    dual_franka,
    g20_hand,
    load_config,
    position_hand,
)

HANDS = {
    "left_hand": {
        "state_topic": "/sharpa/left/joint_states",
        "command_topic": "/sharpa/left/command",
    },
    "right_hand": {
        "state_topic": "/cb_right_hand_state",
        "command_topic": "/cb_right_hand_control_cmd",
        "info_topic": "/cb_right_hand_info",
    },
}


def config(config_file: str | None = None, **overrides) -> DualFrankaConfig:
    return load_config("franka_lsharpa_rg20", HANDS, config_file, overrides)


def franka_lsharpa_rg20(config_file: str | None = None, *, setup=None, **overrides):
    return dual_franka(
        config(config_file, **overrides),
        position_hand(sharpa("left")),
        g20_hand("right"),
        setup=setup,
    )


class HandPresets:
    def resolve(self, hand, names, positions):
        if hand == "sharpa_left":
            codec, tolerance = sharpa("left"), 0.01
            values = codec.decode(SimpleNamespace(name=names, position=positions))
        elif hand == "linker_right":
            if tuple(names) != tuple(f"right_g20_channel_{i}" for i in range(20)):
                raise ValueError("G20 presets must name the twenty ordered slots")
            codec, tolerance = G20Slots("right"), 1.0
            values = codec.decode(SimpleNamespace(name=G20_WIRE, position=positions))
        else:
            raise ValueError(f"unsupported hand preset: {hand}")
        if not np.all(
            np.isfinite(values) & (values >= codec.lower) & (values <= codec.upper)
        ):
            raise ValueError("hand preset exceeds device limits")
        return dict(zip(codec.joints, values, strict=True)), tolerance

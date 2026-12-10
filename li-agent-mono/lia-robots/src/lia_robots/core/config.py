"""Hydra schemas for Embodiment values; OmegaConf cannot merge into the frozen dataclasses they resolve to."""

from __future__ import annotations

from dataclasses import dataclass

from .embodiment import NativeStream


@dataclass
class NativeStreamConfig:
    protocol: str = "ros2"
    address: str = ""
    message_type: str = ""

    def resolve(self) -> NativeStream:
        return NativeStream(self.protocol, self.address, self.message_type)

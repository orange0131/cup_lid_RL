"""Fixed franka_sharpa simulated-device plugin."""

from ..dual_franka.backend import DualFrankaBackend
from .assets import load_model


class FrankaBackend(DualFrankaBackend):
    robot_type = "franka_sharpa"
    load_model = staticmethod(load_model)

    @staticmethod
    def device_protocol(model):
        from .protocol import DeviceProtocol

        return DeviceProtocol(model)

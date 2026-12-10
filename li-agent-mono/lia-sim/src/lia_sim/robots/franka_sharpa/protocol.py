from lia_robots.robots.devices import sharpa
from ..dual_franka.protocol import DeviceProtocol as BaseDeviceProtocol, RadHandProtocol


class DeviceProtocol(BaseDeviceProtocol):
    def __init__(self, model):
        limits = {
            item["name"]: (item["lower"], item["upper"]) for item in model["joints"]
        }
        super().__init__(
            model,
            hand_protocols={
                "left_hand": RadHandProtocol(sharpa("left"), limits),
                "right_hand": RadHandProtocol(sharpa("right"), limits),
            },
        )

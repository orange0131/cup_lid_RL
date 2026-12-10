from lia_robots.robots.devices import wuji
from ..dual_franka.protocol import DeviceProtocol as BaseDeviceProtocol, RadHandProtocol


class DeviceProtocol(BaseDeviceProtocol):
    def __init__(self, model):
        limits = {
            item["name"]: (item["lower"], item["upper"]) for item in model["joints"]
        }
        super().__init__(
            model,
            hand_protocols={
                "left_hand": RadHandProtocol(wuji("left"), limits),
                "right_hand": RadHandProtocol(wuji("right"), limits),
            },
        )

"""The legacy G20 device info endpoint and measured-state bridge."""

import json

from ..dual_franka.bridge import DeviceBridge as BaseDeviceBridge
from .protocol import DeviceProtocol


def encode_status(error):
    info = {
        "hand_joint": "G20",
        "fault": [int(error is not None)] * 20,
        "simulated": True,
        "geometry": "official_l20_right_fallback_uncalibrated",
    }
    if error is not None:
        info["error"] = str(error)
    return json.dumps(info)


class DeviceBridge(BaseDeviceBridge):
    def __init__(self, node, scene, robot_config):
        super().__init__(
            node,
            scene,
            robot_config,
            protocol=DeviceProtocol(scene),
            status_topic=robot_config.right_hand.info_topic,
            encode_status=encode_status,
            arm_velocities=True,
        )

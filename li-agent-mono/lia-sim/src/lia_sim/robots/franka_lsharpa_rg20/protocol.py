"""Fixed Sharpa/G20 device protocols; G20 retains its SDK count semantics."""

import numpy as np

from lia_robots.robots.devices import G20_SLOTS, G20_WIRE, G20Slots, sharpa
from ..dual_franka.protocol import CONTROLLERS, RadHandProtocol
from ..dual_franka.protocol import DeviceProtocol as BaseDeviceProtocol
from ..dual_franka.protocol import controller_config as _controller_config


class G20Protocol:
    """The G20 driver's twenty count slots over the simulated hand's sixteen URDF joints."""

    def __init__(self, model):
        self.codec = G20Slots("right")
        self.joint_names = tuple(model["groups"]["right_hand"])
        if self.joint_names != self.codec.model_joints:
            raise ValueError("G20 model joints disagree with the device codec")
        limits = {
            item["name"]: (item["lower"], item["upper"]) for item in model["joints"]
        }
        self.lower, self.upper = (
            np.array([limits[name][i] for name in self.joint_names]) for i in (0, 1)
        )

    def command(self, names, positions):
        if tuple(names) != G20_WIRE:
            raise ValueError("G20 command must use the SDK's 20 named slots")
        return self.angles(positions)

    def state(self, positions):
        return G20_WIRE, self.counts(positions)

    def angles(self, packet):
        """URDF angles for a twenty-slot count packet; reserved slots are ignored."""
        if len(packet) != len(G20_WIRE):
            raise ValueError("G20 command requires 20 wire slots")
        counts = np.array([packet[slot] for slot, _ in G20_SLOTS], dtype=float)
        if not np.all(
            np.isfinite(counts)
            & (counts >= 0)
            & (counts <= 255)
            & (counts == np.rint(counts))
        ):
            raise ValueError("G20 active slots require integer counts in [0, 255]")
        return self.codec.to_angles(counts, self.lower, self.upper).tolist()

    def counts(self, positions):
        """The twenty-slot packet for measured URDF angles, keyed by joint, with zeroed reserved slots."""
        counts = np.rint(
            self.codec.to_counts(
                [positions[name] for name in self.joint_names], self.lower, self.upper
            )
        )
        if not np.all((counts >= 0) & (counts <= 255)):
            raise ValueError("Measured G20 joint exceeds model count range")
        wire = [0.0] * len(G20_WIRE)
        for (slot, _), count in zip(G20_SLOTS, counts, strict=True):
            wire[slot] = float(count)
        return wire


class DeviceProtocol(BaseDeviceProtocol):
    def __init__(self, model):
        limits = {
            item["name"]: (item["lower"], item["upper"]) for item in model["joints"]
        }
        super().__init__(
            model,
            hand_protocols={
                "left_hand": RadHandProtocol(sharpa("left"), limits),
                "right_hand": G20Protocol(model),
            },
        )

    def sharpa_command(self, names, positions):
        return self.hand_command("left_hand", names, positions)

    def g20_command(self, positions):
        return self.hand_protocols["right_hand"].angles(positions)

    def g20_state(self, positions):
        return self.hand_protocols["right_hand"].counts(positions)


def controller_config(scene, robot_config, physics_hz):
    return _controller_config(
        scene, robot_config, physics_hz, protocol=DeviceProtocol(scene)
    )

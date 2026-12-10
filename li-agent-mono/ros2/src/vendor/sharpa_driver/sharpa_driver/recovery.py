"""Resume the pinned Sharpa HAL from a watchdog stop without replaying its old target."""

import math

from litchi_hardware.hardware.sharpa.mock import MockSharpaHand
from litchi_hardware.hardware.sharpa.sdk_driver import SharpaSdkHand


def _measured_position(values):
    positions = tuple(float(value) for value in values)
    if len(positions) != 22 or not all(math.isfinite(value) for value in positions):
        raise ValueError("Sharpa resume requires 22 finite measured joint positions")
    return positions


class RecoverableSdkHand(SharpaSdkHand):
    def _ensure_enabled(self):
        self._write_joint_position(_measured_position(self._wave.get_states().angles))
        super()._ensure_enabled()

    def resume(self):
        self._ensure_enabled()


class RecoverableMockHand(MockSharpaHand):
    def resume(self):
        positions = _measured_position(self.read_joint_state().position)
        self._stopped = False
        self._write_joint_position(positions)


def create_hand(config, *, use_fake_hardware=False):
    return (RecoverableMockHand if use_fake_hardware else RecoverableSdkHand)(config)

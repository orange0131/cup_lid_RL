"""Wave SE left-hand startup reads for the dual station only."""

import logging
import time

from litchi_hardware.core.errors import CommandRejectedError
from litchi_hardware.hardware.sharpa import SharpaSdkHand

_LOG = logging.getLogger(__name__)
_RETRY_DELAYS = (0.15, 0.3, 0.5)
_INITIAL_SETTINGS = (
    "get_speed_coeff",
    "get_current_coeff",
    "get_control_source",
    "get_control_mode",
)


class LeftWaveHand(SharpaSdkHand):
    """Keep the original SDK's writes, verification and enable lifecycle."""

    def __init__(self, config, sdk_module=None):
        super().__init__(config, sdk_module)
        # The station creates a fresh hand for each connection attempt.
        self._pending_reads = set(_INITIAL_SETTINGS)

    def _read_setting(self, getter_name):
        if getter_name not in self._pending_reads:
            return super()._read_setting(getter_name)
        self._pending_reads.remove(getter_name)
        if getter_name == "get_speed_coeff":
            # The first GET_PARAMETER can race the SDK's GET_PARAM_INFO exchange.
            time.sleep(0.25)
        first = self._startup_read(getter_name)
        if getter_name.endswith("_coeff"):
            time.sleep(0.05)
            second = self._startup_read(getter_name)
            if not 0 <= float(first) <= 1 or first != second:
                raise CommandRejectedError(
                    f"Sharpa left invalid or inconsistent {getter_name}: {first}, {second}"
                )
        return first

    def _startup_read(self, getter_name):
        for delay in _RETRY_DELAYS:
            try:
                return super()._read_setting(getter_name)
            except CommandRejectedError as exc:
                if "get_parameter failed" not in str(exc):
                    raise
                _LOG.warning(
                    "Sharpa left %s: %s, retrying in %.2fs on same connection",
                    self.config.serial, exc, delay,
                )
                time.sleep(delay)
        return super()._read_setting(getter_name)

"""Fixed franka_lsharpa_rg20 simulated-device plugin."""

from ..dual_franka.backend import DualFrankaBackend
from .assets import load_model


class FrankaBackend(DualFrankaBackend):
    robot_type = "franka_lsharpa_rg20"
    load_model = staticmethod(load_model)

    def _physics_options(self):
        # Hard mimics competing with thumb contact and velocity constraints
        # diverged within four native ticks. NVIDIA's compliance starting point
        # is natural_frequency * timestep == 1 with damping_ratio >= 1.
        # Keep source gearing, limits, masses, geometry and drive gains intact.
        return {"mimic_compliance": (float(self.runtime.physics_hz), 1.2)}

    @staticmethod
    def device_protocol(model):
        from .protocol import DeviceProtocol

        return DeviceProtocol(model)

    def _make_bridge(self, node):
        from .bridge import DeviceBridge

        return DeviceBridge(node, self.model, self.config)

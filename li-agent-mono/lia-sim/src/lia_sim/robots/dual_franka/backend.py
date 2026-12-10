"""Native Isaac lifecycle shared by fixed dual-Franka robot plugins."""

from dataclasses import asdict


class DualFrankaBackend:
    def __init__(self, config_file, runtime, output):
        from .. import robot_module

        self.config = robot_module(self.robot_type).config(str(config_file))
        if not self.config.use_sim_time:
            raise ValueError("Simulated device connections require use_sim_time")
        self.robot_id = self.config.robot_id
        self.runtime = runtime
        self.output = output / "robots" / self.robot_id
        self.prim_path = "/World/Robots/" + self.robot_id
        self.activation = self.gains = self.bridge = None

    def _make_bridge(self, node):
        from .bridge import DeviceBridge

        return DeviceBridge(
            node, self.model, self.config, protocol=self.device_protocol(self.model)
        )

    def prepare(self):
        from .physics import prepare

        self.imported, self.model = prepare(
            self.output, self.runtime, self.load_model()
        )

    def _physics_options(self):
        return {}

    def populate(self, stage):
        from .physics import populate

        self.articulation = populate(
            stage,
            self.imported,
            self.model,
            self.output,
            self.prim_path,
            **self._physics_options(),
        )
        # Source URDF coordinates can differ from imported rigid-body frames.
        # Measure the immutable conversion before PhysX applies initial q, then
        # keep markers attached to actual native bodies for external acceptance.
        from ...validate_robots import export_native_frames

        self.native_frames = export_native_frames(
            stage, self.model["robot_path"], self.prim_path, self.output
        )

    def cameras(self, stage):
        from .cameras import cameras

        return cameras(stage, self.model, self.output)

    def control_spec(self):
        import yaml
        from .protocol import controller_config

        config = controller_config(
            self.model,
            self.config,
            self.runtime.physics_hz,
            protocol=self.device_protocol(self.model),
        )
        path = self.output / "controllers.yaml"
        path.write_text(yaml.safe_dump(config))
        return {
            "prim_path": self.prim_path,
            "namespace": "",
            "controller_path": str(path),
        }

    def start(self, node, stage):
        from ...isaac.controllers import Activation
        from ...isaac.gains import DriveGains
        from .protocol import CONTROLLERS

        self.bridge = self._make_bridge(node)
        self.gains = DriveGains(node, stage, self.model["joints"])
        self.activation = Activation(
            node, CONTROLLERS, timeout_s=self.runtime.startup_timeout_s
        )

    def poll(self):
        self.activation.poll()
        return self.activation.ready and self.bridge.last_source_ns > 0

    def reset(self):
        if self.bridge is not None:
            self.bridge.reset()
            self.activation.restart()

    def close(self):
        if self.gains is not None:
            self.gains.close()

    def describe(self):
        return {
            "robot_type": self.config.robot_type,
            "robot_id": self.robot_id,
            "config": asdict(self.config),
        }

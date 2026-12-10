"""Isaac plugins for fixed nominal UR arms, using native ros2_control."""

from dataclasses import asdict
from pathlib import Path
import json

from lia_robots import load_robot_config
from lia_robots.models import fixed_model_ref, load_model


class _URBackend:
    def __init__(self, config_file, runtime, output):
        self.config = load_robot_config(self.robot_type, config_file=config_file)
        if not self.config.use_sim_time:
            raise ValueError("Isaac arm instances require simulation time")
        self.robot_id = self.config.robot_id
        self.runtime = runtime
        self.output = output / "robots" / self.robot_id
        self.prim_path = "/World/Robots/" + self.robot_id
        self.last_source_ns = 0
        self.activation = None

    def prepare(self):
        from ..dual_franka.physics import prepare

        model = load_model(fixed_model_ref(self.robot_type))
        import xml.etree.ElementTree as ET

        by_name = {
            j.get("name"): j
            for j in ET.parse(model.urdf_path).getroot().findall("joint")
        }
        # Nominal free-space verification configuration, not a task target.
        initial = (0.0, -1.57, 1.57, -1.57, -1.57, 0.0)
        joints = []
        for name, value in zip(model.groups["arm"], initial, strict=True):
            spec = model.public_joints[name]
            joints.append(
                {
                    "name": name,
                    "lower": spec.lower,
                    "upper": spec.upper,
                    "initial": value,
                    "kp": 8000.0,
                    "kd": 400.0,
                    "effort_limit": float(by_name[name].find("limit").get("effort")),
                }
            )
        self.model = {
            "robot_path": str(model.urdf_path),
            "joints": joints,
            "mimics": {},
            "hand_roots": {},
            "self_collision": False,
            "gravity_compensation": True,
            "groups": dict(model.groups),
            "model_ref": asdict(model.model_ref),
        }
        self.imported, self.model = prepare(self.output, self.runtime, self.model)

    def populate(self, stage):
        from ..dual_franka.physics import populate

        self.articulation = populate(
            stage, self.imported, self.model, self.output, self.prim_path
        )
        from ...validate_robots import export_native_frames

        self.native_frames = export_native_frames(
            stage, self.model["robot_path"], self.prim_path, self.output
        )

    def cameras(self, stage):
        return {}  # The explicitly configured scene owns the overview camera.

    def control_spec(self):
        import yaml

        namespace = self.config.namespace
        config = {
            namespace + "/controller_manager": {
                "ros__parameters": {
                    "use_sim_time": True,
                    "update_rate": self.runtime.physics_hz,
                    "joint_state_broadcaster": {
                        "type": "joint_state_broadcaster/JointStateBroadcaster"
                    },
                    "arm_controller": {
                        "type": "joint_trajectory_controller/JointTrajectoryController"
                    },
                }
            },
            namespace + "/arm_controller": {
                "ros__parameters": {
                    "use_sim_time": True,
                    "joints": self.model["groups"]["arm"],
                    "command_interfaces": ["position"],
                    "state_interfaces": ["position", "velocity"],
                    "open_loop_control": False,
                    "constraints": {
                        "goal_time": 5.0,
                        "stopped_velocity_tolerance": 0.05,
                    },
                }
            },
        }
        path = self.output / "controllers.yaml"
        path.write_text(yaml.safe_dump(config))
        return {
            "prim_path": self.prim_path,
            "namespace": namespace,
            "controller_path": str(path),
        }

    def start(self, node, stage):
        from ...isaac.controllers import Activation
        from sensor_msgs.msg import JointState
        from rclpy.qos import qos_profile_sensor_data

        self.activation = Activation(
            node,
            ("joint_state_broadcaster", "arm_controller"),
            namespace=self.config.namespace,
            timeout_s=self.runtime.startup_timeout_s,
        )

        def receive(message):
            self.last_source_ns = (
                message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            )

        self.subscription = node.create_subscription(
            JointState,
            self.config.namespace + "/joint_states",
            receive,
            qos_profile_sensor_data,
        )

    def poll(self):
        self.activation.poll()
        return self.activation.ready and self.last_source_ns > 0

    def reset(self):
        self.last_source_ns = 0
        if self.activation is not None:
            self.activation.restart()

    def close(self):
        pass

    def describe(self):
        return {
            "robot_type": self.robot_type,
            "robot_id": self.robot_id,
            "config": asdict(self.config),
        }


class UR5eBackend(_URBackend):
    robot_type = "ur5e"


class UR10eBackend(_URBackend):
    robot_type = "ur10e"

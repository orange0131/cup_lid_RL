"""Native controllers and hand protocol delegation for fixed dual-Franka models."""

from types import SimpleNamespace


CONTROLLERS = (
    "joint_state_broadcaster",
    "left_arm_controller",
    "right_arm_controller",
    "left_hand_controller",
    "right_hand_controller",
)


class RadHandProtocol:
    """A named rad hand codec whose public joints are native simulation joints."""

    def __init__(self, codec, limits):
        self.codec = codec
        self.joint_names = codec.joints
        self.limits = limits

    def command(self, names, positions):
        expected = self.joint_names
        if set(names) not in (set(expected), set(self.codec.wire)) or len(names) != len(
            expected
        ):
            raise ValueError(f"Hand command must identify all {len(expected)} joints")
        targets = self.codec.decode(SimpleNamespace(name=names, position=positions))
        result = []
        for name, value in zip(expected, targets, strict=True):
            lo, hi = self.limits[name]
            # PhysX can leave a sub-microradian residual at an authored hard limit.
            if not lo - 1e-6 <= value <= hi + 1e-6:
                raise ValueError(f"Hand target exceeds limits: {name}")
            result.append(min(hi, max(lo, value)))
        return result

    def state(self, positions):
        return self.codec.wire, [positions[name] for name in self.joint_names]


class DeviceProtocol:
    """The concrete assembly injects both hand codecs; groups carry no device inference."""

    def __init__(self, model, *, hand_protocols):
        self.joint_names = tuple(item["name"] for item in model["joints"])
        self.limits = {
            item["name"]: (item["lower"], item["upper"]) for item in model["joints"]
        }
        self.arm_names = {
            group: tuple(model["groups"][group]) for group in ("left_arm", "right_arm")
        }
        self.hand_names = {
            group: tuple(model["groups"][group])
            for group in ("left_hand", "right_hand")
        }
        if set(hand_protocols) != set(self.hand_names):
            raise ValueError("Fixed assembly requires a protocol for both hands")
        self.hand_protocols = hand_protocols
        self.hand_codecs = {
            group: protocol.codec for group, protocol in hand_protocols.items()
        }
        for group, protocol in hand_protocols.items():
            if self.hand_names[group] != protocol.joint_names:
                raise ValueError(
                    f"Model joint order differs from fixed device protocol: {group}"
                )

    def hand_command(self, group, names, positions):
        return self.hand_protocols[group].command(names, positions)

    def hand_state(self, group, positions):
        return self.hand_protocols[group].state(positions)


def controller_config(scene, robot_config, physics_hz, *, protocol):
    # Native controller endpoints are deliberately fixed; the instance routes
    # the existing robot API to these action servers without a proxy action server.
    if (robot_config.left_arm.action, robot_config.right_arm.action) != (
        "/left_arm_controller/follow_joint_trajectory",
        "/right_arm_controller/follow_joint_trajectory",
    ):
        raise ValueError(
            "Isaac requires the native left_arm_controller and right_arm_controller action endpoints"
        )
    config = {
        "controller_manager": {
            "ros__parameters": {"update_rate": physics_hz, "use_sim_time": True}
        }
    }
    config["controller_manager"]["ros__parameters"]["joint_state_broadcaster"] = {
        "type": "joint_state_broadcaster/JointStateBroadcaster"
    }
    for group, names in (protocol.arm_names | protocol.hand_names).items():
        name = group + "_controller"
        # This controller ships with Isaac's native ros2_control distribution.
        # Hands use its trajectory topic; arms retain the native action servers.
        config["controller_manager"]["ros__parameters"][name] = {
            "type": "joint_trajectory_controller/JointTrajectoryController"
        }
        params = {
            "joints": list(names),
            "use_sim_time": True,
            "command_interfaces": ["position"],
            "state_interfaces": ["position", "velocity"],
            "open_loop_control": False,
            "constraints": {"goal_time": 5.0, "stopped_velocity_tolerance": 0.05},
        }
        config[name] = {"ros__parameters": params}
    return config

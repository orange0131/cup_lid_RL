"""Validate a fixed dual-Franka assembly against native Isaac physics feedback."""

import argparse
import json
import os
from pathlib import Path
import threading
import time
import traceback

from inspect_robots.types import Action
from lia_robots.robots.devices import G20_SLOTS


class NativeFeedback:
    """Observe ros2_control feedback independently of simulated device codecs."""

    def __enter__(self):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState

        self.context = Context()
        rclpy.init(args=[], context=self.context)
        self.node = Node("lia_native_validation", context=self.context)
        self.condition = threading.Condition()
        self.samples = []
        self.node.create_subscription(
            JointState, "/joint_states", self.receive, qos_profile_sensor_data
        )
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        try:
            self.latest()
        except BaseException:
            self.__exit__()
            raise
        return self

    def receive(self, message):
        if len(message.name) != len(message.position):
            return
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        with self.condition:
            self.samples.append(
                (stamp, dict(zip(message.name, message.position, strict=True)))
            )
            self.condition.notify_all()

    def latest(self, *, after=None, timeout_s=30.0):
        with self.condition:
            if not self.condition.wait_for(
                lambda: self.samples and (after is None or self.samples[-1][0] > after),
                timeout=timeout_s,
            ):
                raise TimeoutError("Missing fresh native /joint_states feedback")
            return self.samples[-1]

    def __exit__(self, *args):
        self.executor.shutdown()
        self.thread.join(timeout=2)
        self.node.destroy_node()
        self.context.shutdown()


def _inspect(embodiment, output):
    import numpy as np
    from inspect_robots.eval import eval
    from inspect_robots.policy import PolicyConfig, PolicyInfo
    from inspect_robots.scene import Scene
    from inspect_robots.scorer import Score
    from inspect_robots.task import Task
    from inspect_robots.types import Action, ActionChunk

    class Completed:
        name = "completed"

        def __call__(self, trial, target):
            return Score(value=1.0)

    class Hold:
        config = PolicyConfig()

        def __init__(self, info):
            self.info = PolicyInfo(
                "hold_measured_position", info.action_space, info.observation_space
            )
            self.low, self.high = info.action_space.low, info.action_space.high

        def reset(self, scene):
            pass

        def act(self, observation):
            # Measured limit poses have small PhysX numerical residuals.
            return ActionChunk(
                (Action(np.clip(observation.state["joint_pos"], self.low, self.high)),)
            )

    results = eval(
        Task(
            "lia_isaac_smoke",
            [Scene("hold", "Hold the measured pose")],
            Completed(),
            max_steps=1,
        ),
        Hold(embodiment.info),
        embodiment,
        log_dir=str(output / "inspect"),
        fail_on_error=True,
    )
    log = results[0]
    if log.status != "success" or log.stats.total_steps != 1:
        raise RuntimeError(f"Inspect workflow failed: {log.status}")
    return {
        "status": log.status,
        "steps": log.stats.total_steps,
        "is_simulated": embodiment.info.is_simulated,
        "capabilities": sorted(embodiment.info.capabilities),
        "scope": "one-step evaluation workflow; no manipulation task success claim",
    }


def track(embodiment, native, target, native_joint, expected, *, timeout_s=30.0):
    """Step toward `target` until native feedback of `native_joint` reaches `expected`.

    Returns the last observation with the native sample that ended the wait.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        observation = embodiment.step(Action(target)).observation
        stamp, positions = native.latest()
        if (
            abs(positions[native_joint] - expected) <= 0.03
            or time.monotonic() > deadline
        ):
            return observation, stamp, positions


def validate(config_file, output, *, inspect=True):
    import numpy as np
    from inspect_robots.scene import Scene
    import yaml
    from .control import SceneControl
    from .episode import SceneEpisodes
    from .robots import load_device_protocol, load_robot_model, robot_module

    robot_type = yaml.safe_load(Path(config_file).read_text())["robot_type"]
    module = robot_module(robot_type)
    config = module.config(str(config_file))
    if not config.use_sim_time:
        raise ValueError(
            "Acceptance requires a simulated-device instance with use_sim_time"
        )
    model = load_robot_model(robot_type)
    protocol = load_device_protocol(robot_type, model)
    report = {
        "robot_type": robot_type,
        "robot_id": config.robot_id,
        "independent_joint_count": len(model["joints"]),
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
        "feedback_source": "/joint_states (native ros2_control)",
        "actuation": [],
    }
    with SceneControl() as control, NativeFeedback() as native:
        embodiment = getattr(module, robot_type)(
            str(config_file), setup=SceneEpisodes(control), control_hz=10.0
        )
        try:
            labels = embodiment.info.action_space.semantics.dim_labels
            low, high = (
                embodiment.info.action_space.low,
                embodiment.info.action_space.high,
            )
            groups = {
                group: tuple(joints)
                for group, joints in zip(
                    ("left_arm", "right_arm", "left_hand", "right_hand"),
                    np.split(
                        np.array(labels),
                        np.cumsum(
                            [
                                len(protocol.arm_names["left_arm"]),
                                len(protocol.arm_names["right_arm"]),
                                len(protocol.hand_names["left_hand"]),
                            ]
                        ),
                    ),
                )
            }
            observation = embodiment.reset(Scene("validate", "Validate devices"))
            report["clock_id"] = embodiment.clock.id
            report["cameras"] = {}
            for name, image in observation.images.items():
                if float(image.std()) < 1.0:
                    raise RuntimeError(
                        f"Camera did not deliver a nonuniform frame: {name}"
                    )
                report["cameras"][name] = {
                    "height": image.shape[0],
                    "width": image.shape[1],
                    "source_time_s": observation.image_times[name],
                    "pixel_std": float(image.std()),
                }
            last = observation

            def actuate(group, joint, delta):
                nonlocal last
                index = labels.index(joint)
                target = np.clip(last.state["joint_pos"], low, high)
                target[index] += delta
                before_ns, before = native.latest()
                member = groups[group].index(joint)
                physical_joint = (protocol.arm_names | protocol.hand_names)[group][
                    member
                ]
                expected = target[index]
                if group == "right_hand" and robot_type == "franka_lsharpa_rg20":
                    counts = target[[labels.index(name) for name in groups[group]]]
                    packet = [0.0] * 20
                    for value, (slot, _) in zip(counts, G20_SLOTS, strict=True):
                        packet[slot] = value
                    expected = protocol.g20_command(packet)[member]
                last, after_ns, after = track(
                    embodiment, native, target, physical_joint, expected
                )
                movement = after[physical_joint] - before[physical_joint]
                requested = expected - before[physical_joint]
                error = abs(after[physical_joint] - expected)
                if (
                    after_ns <= before_ns
                    or movement * requested <= 0
                    or abs(movement) < abs(requested) * 0.5
                    or error > 0.03
                ):
                    raise RuntimeError(
                        f"{group} native motion disagrees: delta={movement}, target delta={requested}, error={error}"
                    )
                report["actuation"].append(
                    {
                        "group": group,
                        "joint": joint,
                        "target": float(target[index]),
                        "native_joint": physical_joint,
                        "native_before_rad": before[physical_joint],
                        "native_target_rad": expected,
                        "native_after_rad": after[physical_joint],
                        "native_delta_rad": movement,
                        "native_error_rad": error,
                        "before_time_ns": before_ns,
                        "after_time_ns": after_ns,
                    }
                )
                print(
                    f"MEASURED {group}: delta={movement:.6f} rad, error={error:.6f} rad",
                    flush=True,
                )

            actuate("left_arm", "left_fr3v2_joint1", 0.08)
            actuate("right_arm", "right_fr3v2_joint1", -0.08)
            if robot_type == "franka_lsharpa_rg20":
                actuate("left_hand", "left_index_MCP_FE", 0.25)
                actuate("right_hand", "right_index_finger_base", -40)
            else:
                for group in ("left_hand", "right_hand"):
                    for joint in groups[group]:
                        index = labels.index(joint)
                        measured = last.state["joint_pos"][index]
                        delta = 0.15 if measured + 0.15 <= high[index] else -0.15
                        if not low[index] <= measured + delta <= high[index]:
                            raise ValueError(
                                f"Joint lacks range for actuation acceptance: {joint}"
                            )
                        actuate(group, joint, delta)
                report["hand_joint_coverage"] = {
                    group: list(groups[group]) for group in ("left_hand", "right_hand")
                }
            initial = {item["name"]: item["initial"] for item in model["joints"]}
            last = embodiment.reset(Scene("validate", "Validate devices"), seed=42)
            first_ns, first = native.latest()
            initial_error = max(
                abs(first[name] - value) for name, value in initial.items()
            )
            if initial_error > 0.03:
                raise RuntimeError(
                    f"Reset did not restore native joint poses: {initial_error}"
                )
            last = embodiment.reset(Scene("validate", "Validate devices"), seed=42)
            second_ns, second = native.latest()
            repeated_error = max(abs(first[name] - second[name]) for name in initial)
            if repeated_error > 0.03:
                raise RuntimeError(f"Repeated reset differs: {repeated_error}")
            report["reset"] = {
                "seed": 42,
                "initial_joint_error_rad": initial_error,
                "repeat_joint_error_rad": repeated_error,
                "first_time_ns": first_ns,
                "second_time_ns": second_ns,
            }
            actuate("left_arm", "left_fr3v2_joint1", 0.05)
            if robot_type != "franka_lsharpa_rg20":
                actuate("right_arm", "right_fr3v2_joint1", -0.05)
                for group in ("left_hand", "right_hand"):
                    actuate(group, groups[group][0], 0.15)
            if inspect:
                report["inspect"] = _inspect(embodiment, output)
            report["native_samples"] = len(native.samples)
        finally:
            embodiment.close()
    report["status"] = "passed"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot-config",
        type=Path,
        default=Path("data/robots/franka_lsharpa_rg20.isaac.yaml"),
    )
    parser.add_argument("--output", type=Path, default=Path("logs/lia-sim/validation"))
    parser.add_argument("--no-inspect", action="store_true")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        report = validate(args.robot_config, args.output, inspect=not args.no_inspect)
        code = 0
    except Exception as error:
        traceback.print_exc()
        report, code = {"status": "failed", "error": str(error)}, 1
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

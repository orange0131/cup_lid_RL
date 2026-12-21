"""Read-only leader and glove inputs. The existing worker is the sole writer."""

import json
import os
from pathlib import Path
from .pedal import Pedal
import sys

import numpy as np

SIDES = ("left", "right")


def dependencies():
    root = Path(os.environ["SHARPA_GELLO_REPO"])
    gello = Path(os.environ["SHARPA_ROS_PROJECT"]).parent / "gello_software"
    sys.path[:0] = [
        str(root / "adapters/pico/src"),
        str(gello),
        str(gello / "third_party/DynamixelSDK/python/src"),
    ]
    sys.path.append("/usr/lib/python3/dist-packages")
    from pico_bimanual_franka_teleop.gello_input import DualGelloJointInput, load_gello_config
    from pico_bimanual_franka_teleop.joint_mapping import RelativeJointMapper
    from gello.dynamixel.driver import DynamixelDriver  # noqa: F401

    return DualGelloJointInput, load_gello_config(root / "config/modes/gello.yaml"), RelativeJointMapper


def transition(mode, key):
    if key == "B" or mode == "end":
        return "end"
    if key == "A":
        return "hold" if mode == "human" else "human"
    if key == "C" and mode in ("hold", "human"):
        return "resume"
    return mode


class Inputs:
    def __init__(self, node):
        import yaml
        from geometry_msgs.msg import PoseArray
        from sensor_msgs.msg import JointState
        from rclpy.qos import qos_profile_sensor_data
        from teleop_core.safety import LOWER_LIMITS, UPPER_LIMITS
        from deploy.fr3_sharpa_runtime.protocol import SHARPA_JOINT_NAMES

        reader, cfg, mapper = dependencies()
        self.node = node
        self.mode = "policy"
        self.hands = {}
        self.maps = {}
        self.keypoints = {side: {} for side in SIDES}
        self.waiting = {side: {} for side in SIDES}
        self.pedal = Pedal()
        schema = json.loads(Path(os.environ["SHARPA_SCHEMA_PATH"]).read_text())
        if tuple(schema["joint_names"]) != SHARPA_JOINT_NAMES or schema["unit"] != "rad":
            raise ValueError("Hand schema mismatch")
        self.names = SHARPA_JOINT_NAMES
        self.bounds = np.array(schema["joint_limits"])
        gateway = yaml.safe_load(Path(os.environ["SHARPA_GATEWAY_CONFIG"]).read_text())
        cap = gateway["teleop_safety_gateway"]["ros__parameters"]["max_joint_speed"]
        self.subs = []
        for i, side in enumerate(SIDES):
            params = getattr(cfg, side)
            arm = slice(7 * i, 7 * i + 7)
            self.maps[side] = mapper(
                LOWER_LIMITS[arm],
                UPPER_LIMITS[arm],
                params.max_relative_delta,
                params.joint_sensitivity,
                min(cap, cfg.max_target_velocity),
                1 / 30,
                params.joint_limit_margin,
            )
            topic = f"/teleop/sharpa/{side}/target"
            self.subs.append(
                node.create_subscription(
                    JointState, topic, lambda m, s=side: self.glove(s, m), qos_profile_sensor_data
                )
            )
            self.subs.append(
                node.create_subscription(
                    PoseArray,
                    f"/manus/{side}/keypoints",
                    lambda m, s=side: self.points(s, m),
                    qos_profile_sensor_data,
                )
            )
        self.reader = reader(cfg, self)

    def poll(self):
        return dict.fromkeys(SIDES, True)

    def deny(self, side, reason):
        raise RuntimeError(f"{side}: {reason}")

    def points(self, side, message):
        xyz = np.asarray([[p.position.x, p.position.y, p.position.z] for p in message.poses])
        self.pair(side, message, self.keypoints, xyz.shape == (25, 3) and np.isfinite(xyz).all())

    def glove(self, side, message):
        self.pair(
            side, message, self.waiting, (tuple(message.name), np.asarray(message.position, dtype=float))
        )

    def pair(self, side, message, queue, value):
        stamp = message.header.stamp
        stamp = stamp.sec * 10**9 + stamp.nanosec
        queue[side][stamp] = value
        if len(queue[side]) > 100:
            queue[side].pop(next(iter(queue[side])))
        if stamp in self.keypoints[side] and stamp in self.waiting[side]:
            valid = self.keypoints[side].pop(stamp)
            target = self.waiting[side].pop(stamp)
            if not valid:
                self.hands.pop(side, None)
            elif stamp > self.hands.get(side, (0,))[0]:
                self.hands[side] = (stamp, *target)

    def read(self):
        sample = self.reader.sample()
        if sample is None or not all(sample.activations.values()):
            raise RuntimeError("Missing or stale GELLO input")
        hands = {}
        for side in SIDES:
            stamp, names, q = self.hands[side]
            if not 0 <= self.node.get_clock().now().nanoseconds - stamp <= 200_000_000:
                raise RuntimeError(f"Stale {side} Manus target")
            if names != self.names or q.shape != (22,) or not np.isfinite(q).all():
                raise ValueError(f"Invalid {side} Manus joints")
            if (q < self.bounds[:, 0]).any() or (q > self.bounds[:, 1]).any():
                raise ValueError(f"Out-of-range {side} Manus target")
            hands[side] = q
        return sample.positions, hands

    def ready(self):
        for side in SIDES:
            topic = f"/teleop/sharpa/{side}/target"
            if self.node.count_publishers(topic) != 1:
                raise RuntimeError(f"Require one input-only Manus publisher on {topic}")
        self.read()
        if list(self.pedal.keys()) or self.pedal.down:
            raise RuntimeError("Pedal pressed before RTC started")

    def tick(self, previous, feedback, now):
        from deploy.fr3_sharpa_runtime.sdk_direct import SDK_SLEW_LIMIT_RAD
        from deploy.fr3_sharpa_runtime.preflight import FIRST_TARGET_LIMITS_RAD, GROUP_SLICES

        events = list(self.pedal.keys())
        old = self.mode
        for key in events:
            self.mode = transition(self.mode, key)
        if events:
            print(f"Pedal {events} -> {self.mode}", file=sys.stderr, flush=True)
        if self.mode == "policy":
            return None
        if self.mode == "end":
            return previous.copy()
        leaders, hands = self.read()
        for name, part in GROUP_SLICES.items():
            if np.max(np.abs(previous[part] - feedback[part])) > FIRST_TARGET_LIMITS_RAD[name]:
                raise RuntimeError(f"Unsafe takeover tracking error: {name}")
        command = previous.copy()
        if self.mode == "human":
            for side, base in zip(SIDES, (0, 29)):
                arm, hand = slice(base, base + 7), slice(base + 7, base + 29)
                if old != "human":
                    self.maps[side].reset()
                command[arm] = self.maps[side].update(
                    leaders[side], True, feedback[arm], now=now, engage_target=previous[arm]
                )
                step = min(SDK_SLEW_LIMIT_RAD / 2, 1 / 30)
                command[hand] += np.clip(hands[side] - previous[hand], -step, step)
        return command

    def close(self):
        self.reader.close()
        self.pedal.close()


if __name__ == "__main__":
    _, cfg, _ = dependencies()
    print("Input imports OK. No devices opened.", cfg.joint_ids)

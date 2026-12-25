"""Read-only leader and glove inputs. The existing worker is the sole writer."""

import json
import os
from pathlib import Path
from .pedal import Pedals
from .gello import Leaders, SIDES
from .right_hand import RightHandTransfer
from .right_arm import TrackedArm
import sys

import numpy as np


def dependencies():
    root = Path(os.environ["SHARPA_GELLO_REPO"])
    gello = Path(os.environ["SHARPA_ROS_PROJECT"]).parent / "gello_software"
    sys.path[:0] = [
        str(root / "adapters/pico/src"),
        str(gello),
        str(gello / "third_party/DynamixelSDK/python/src"),
    ]
    sys.path.append("/usr/lib/python3/dist-packages")
    from pico_bimanual_franka_teleop.gello_input import load_gello_config
    from pico_bimanual_franka_teleop.joint_mapping import RelativeJointMapper
    from gello.dynamixel.driver import DynamixelDriver  # noqa: F401

    return (
        Leaders,
        load_gello_config(root / "config/modes/gello.yaml"),
        RelativeJointMapper,
    )


TELEOP_SIDES = ("right",)
HOME_KEYS = ("B", "arm_home")


def transition(mode, key):
    if key in HOME_KEYS or mode == "end":
        return "end"
    if key == "A":
        return "human" if mode == "hold" else "hold"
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
        self.home_requested = False
        self.hands = {}
        self.maps = {}
        self.transfer = None
        self.keypoints = {side: {} for side in SIDES}
        self.waiting = {side: {} for side in SIDES}
        self.active_arms = set()
        schema = json.loads(Path(os.environ["SHARPA_SCHEMA_PATH"]).read_text())
        if (
            tuple(schema["joint_names"]) != SHARPA_JOINT_NAMES
            or schema["unit"] != "rad"
        ):
            raise ValueError("Hand schema mismatch")
        self.names = SHARPA_JOINT_NAMES
        self.bounds = np.array(schema["joint_limits"])
        gateway = yaml.safe_load(Path(os.environ["SHARPA_GATEWAY_CONFIG"]).read_text())
        cap = gateway["teleop_safety_gateway"]["ros__parameters"]["max_joint_speed"]
        self.subs = []
        for side in TELEOP_SIDES:
            i = SIDES.index(side)
            params = getattr(cfg, side)
            arm = slice(7 * i, 7 * i + 7)
            self.maps[side] = TrackedArm(
                mapper(
                    LOWER_LIMITS[arm],
                    UPPER_LIMITS[arm],
                    params.max_relative_delta,
                    params.joint_sensitivity,
                    min(cap, cfg.max_target_velocity),
                    1 / 30,
                    params.joint_limit_margin,
                )
            )
            topic = f"/teleop/sharpa/{side}/target"
            self.subs.append(
                node.create_subscription(
                    JointState,
                    topic,
                    lambda m, s=side: self.glove(s, m),
                    qos_profile_sensor_data,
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
        self.pedal = Pedals()
        try:
            self.reader = reader(cfg, sides=TELEOP_SIDES)
        except BaseException:
            self.pedal.close()
            raise

    def points(self, side, message):
        xyz = np.asarray(
            [[p.position.x, p.position.y, p.position.z] for p in message.poses]
        )
        self.pair(
            side,
            message,
            self.keypoints,
            xyz.shape == (25, 3) and np.isfinite(xyz).all(),
        )

    def glove(self, side, message):
        self.pair(
            side,
            message,
            self.waiting,
            (tuple(message.name), np.asarray(message.position, dtype=float)),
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
        if sample is None or not sample.activations.get("right"):
            raise RuntimeError("Missing or stale GELLO input")
        missing = [side for side in TELEOP_SIDES if side not in self.hands]
        if missing:
            raise RuntimeError(
                f"Missing paired Manus keypoints and Sharpa targets: {', '.join(missing)}. "
                "Check the glove terminal for missing frames or rejected V4 joint angles."
            )
        hands = {}
        for side in TELEOP_SIDES:
            stamp, names, q = self.hands[side]
            if not 0 <= self.node.get_clock().now().nanoseconds - stamp <= 200_000_000:
                raise RuntimeError(f"Stale {side} Manus target")
            if names != self.names or q.shape != (22,) or not np.isfinite(q).all():
                raise ValueError(f"Invalid {side} Manus joints")
            if (q < self.bounds[:, 0]).any() or (q > self.bounds[:, 1]).any():
                raise ValueError(f"Out-of-range {side} Manus target")
            hands[side] = q
        return sample.positions, hands

    def ready(self, *, start_stream=False):
        if start_stream:
            self.reader.sample(arm=True)
        self.reader.report()
        for side in TELEOP_SIDES:
            topic = f"/teleop/sharpa/{side}/target"
            if self.node.count_publishers(topic) != 1:
                raise RuntimeError(f"Require one input-only Manus publisher on {topic}")
        self.read()
        if list(self.pedal.keys()) or self.pedal.down:
            raise RuntimeError("Pedal pressed before RTC started")

    def tick(self, previous, feedback, now):
        from deploy.fr3_sharpa_runtime.preflight import (
            FIRST_TARGET_LIMITS_RAD,
            GROUP_SLICES,
        )

        events = list(self.pedal.keys())
        old = self.mode
        # Coalesce simultaneous A edges. One control tick cannot skip the pause.
        if self.mode != "end":
            if any(key in HOME_KEYS for key in events):
                self.home_requested = True
                self.mode = "end"
            elif "A" in events:
                self.mode = transition(old, "A")
            elif "C" in events:
                self.mode = transition(old, "C")

        entering = old == "hold" and self.mode == "human"
        if self.mode != "human":
            self.active_arms.clear()
            self.transfer = None
        elif entering:
            self.maps["right"].reset()
            # Require a separate arm pedal press after every hand takeover.
            self.active_arms.clear()
        elif "arm_right" in events:
            self.maps["right"].reset()
            self.active_arms.symmetric_difference_update({"right"})

        if events:
            print(
                f"Pedal {events} -> {self.mode} arms={sorted(self.active_arms)}"
                f" home_requested={self.home_requested}",
                file=sys.stderr,
                flush=True,
            )
        if self.mode == "policy":
            return None
        if self.mode == "end":
            return previous.copy()

        # The ROS worker checks fresh measured state for all four devices.
        # Both FR3 tracking guards stay active, including while holding.
        for name in ("left_fr3", "right_fr3"):
            part = GROUP_SLICES[name]
            if (
                np.max(np.abs(previous[part] - feedback[part]))
                > FIRST_TARGET_LIMITS_RAD[name]
            ):
                raise RuntimeError(f"Unsafe takeover tracking error: {name}")

        command = previous.copy()
        if self.mode != "human":
            return command

        try:
            leaders, hands = self.read()
        except (RuntimeError, ValueError) as error:
            if not entering:
                raise
            self.mode = "hold"
            self.active_arms.clear()
            print(
                f"Right takeover blocked; still holding. Press A again after recovery: {error}",
                file=sys.stderr,
                flush=True,
            )
            return command

        arm = GROUP_SLICES["right_fr3"]
        hand = GROUP_SLICES["right_sharpa"]
        if entering:
            self.transfer = RightHandTransfer(
                previous[hand], feedback[hand], now, self.bounds
            )
        command[hand] = self.transfer.update(
            previous[hand], feedback[hand], hands["right"], now
        )
        if "right" in self.active_arms:
            command[arm] = self.maps["right"].update(
                leaders["right"],
                previous[arm],
                feedback[arm],
                now,
            )
        return command

    def close(self):
        self.reader.close()
        self.pedal.close()


if __name__ == "__main__":
    _, cfg, _ = dependencies()
    print("Input imports OK. No devices opened.", cfg.joint_ids)

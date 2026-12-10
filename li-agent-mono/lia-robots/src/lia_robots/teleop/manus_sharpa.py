"""Publish left Manus/V4 input for the EXPO control authority."""

import argparse
from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from ..core.lock import DeviceLock
from ..core.ros import Ros
from ..robots.devices import SHARPA_JOINTS, sharpa

TOPIC = "/teleop/sharpa/left/target"


def assert_dongle_available(
    serial, *, usb_root=Path("/sys/bus/usb/devices"), proc_root=Path("/proc")
):
    if serial is None:
        return
    devices = []
    for device in usb_root.iterdir():
        try:
            if (device / "serial").read_text().strip().upper() == serial.upper():
                devices.append(
                    Path(
                        f"/dev/bus/usb/{int((device / 'busnum').read_text()):03d}/"
                        f"{int((device / 'devnum').read_text()):03d}"
                    )
                )
        except (OSError, ValueError):
            continue
    if len(devices) != 1:
        raise RuntimeError(f"expected one connected Manus dongle {serial}")
    owners = set()
    for process in proc_root.iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            for descriptor in (process / "fd").iterdir():
                try:
                    if descriptor.readlink() == devices[0]:
                        owners.add(int(process.name))
                except OSError:
                    continue
        except OSError:
            continue
    if owners:
        raise RuntimeError(
            f"Manus dongle {serial} is already in use by PID(s) {sorted(owners)}; "
            "reuse the existing glove input service instead of starting another SDK"
        )


def load_retargeter(workspace):
    root = Path(workspace).expanduser().resolve()
    source = root / "ros2/src/manus_sharpa_teleop/manus_sharpa_teleop"
    prefixes = [
        root / "ros2/install" / package
        for package in ("manus_sharpa_teleop", "sharpa_wave_description")
    ]
    for path in (source, *prefixes):
        if not path.is_dir():
            raise FileNotFoundError(path)
    os.environ["AMENT_PREFIX_PATH"] = os.pathsep.join(
        [*(str(path) for path in prefixes), os.environ.get("AMENT_PREFIX_PATH", "")]
    )
    sys.path.insert(0, str(source))
    try:
        module = importlib.import_module("manus_sharpa_teleop.v4_retargeter")
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise ValueError("V4 retargeter came from another workspace")
        return module.SharpaV4Retargeter(
            module.V4RetargetingConfig(
                worker_python=str(root / ".pixi/envs/retarget-v4/bin/python"),
                response_timeout_s=2.0,
            )
        )
    finally:
        sys.path.remove(str(source))


def target_message(action, stamp):
    from sensor_msgs.msg import JointState

    names = tuple(action.features["joint_names"])
    positions = np.asarray(action.features["joint_position"], dtype=float)
    if len(names) != 22 or set(names) != set(SHARPA_JOINTS):
        raise ValueError("V4 must return exactly the canonical 22 Sharpa joints")
    if positions.shape != (22,) or not np.isfinite(positions).all():
        raise ValueError("V4 positions must be 22 finite rad values")
    values = positions[[names.index(name) for name in SHARPA_JOINTS]]
    codec = sharpa("left")
    limited = np.clip(values, codec.lower, codec.upper)
    adjustments = [
        dict(
            joint=codec.joints[i],
            raw_target_rad=float(values[i]),
            limited_target_rad=float(limited[i]),
            correction_rad=float(limited[i] - values[i]),
        )
        for i in np.flatnonzero(values != limited)
    ]
    message = JointState(name=list(codec.joints), position=limited.tolist())
    message.header.stamp = stamp
    return message, adjustments


def run(settings, seconds):
    from litchi_hardware.core.types import HandSide
    from litchi_hardware.hardware.manus import ManusNativeConfig, create_tracker
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    calibration = Path(settings["calibration_directory"]).expanduser().resolve()
    if not (calibration / "Calibration_left.mcal").is_file():
        raise FileNotFoundError(calibration / "Calibration_left.mcal")
    with ExitStack() as stack:
        lock = DeviceLock()
        lock.acquire(["manus:integrated"])
        stack.callback(lock.release)
        assert_dongle_available(settings.get("dongle_serial"))
        retargeter = load_retargeter(settings["workspace"])
        stack.callback(retargeter.close)
        tracker = create_tracker(
            ManusNativeConfig(
                name="expo_left_glove",
                frame_timeout_s=0.02,
                calibration_directory=str(calibration),
            ),
            use_fake_hardware=False,
        )
        stack.callback(tracker.disconnect)
        tracker.connect()
        ros = Ros("expo_manus_sharpa_input")
        stack.callback(ros.close)
        publisher = ros.node.create_publisher(
            JointState, TOPIC, qos_profile_sensor_data
        )
        print(f"Input only: Manus → Sharpa V4 → {TOPIC}", flush=True)
        start = report = time.monotonic()
        previous = None
        published = dropped = limited_frames = 0
        read_timeouts = 0
        last_frame_at = None
        max_frame_gap_s = 0.0
        last_gap_report = -float("inf")
        last_limit_report = -float("inf")
        solve_times = []
        while seconds == 0 or time.monotonic() - start < seconds:
            try:
                frame = tracker.read_frame(HandSide.LEFT)
            except TimeoutError:
                read_timeouts += 1
                now = time.monotonic()
                gap_start = start if last_frame_at is None else last_frame_at
                if (
                    now - gap_start >= (2 if last_frame_at is None else 0.1)
                    and now - last_gap_report >= 2
                ):
                    print(
                        json.dumps(
                            {
                                "event": "manus_frame_gap",
                                "phase": "waiting_first_frame"
                                if last_frame_at is None
                                else "streaming_gap",
                                "gap_ms": round((now - gap_start) * 1000, 1),
                                "read_timeouts": read_timeouts,
                            }
                        ),
                        flush=True,
                    )
                    last_gap_report = now
                continue
            now = time.monotonic()
            if last_frame_at is not None:
                max_frame_gap_s = max(max_frame_gap_s, now - last_frame_at)
            last_frame_at = now
            identity = frame.sequence, frame.timestamp_s
            if previous is not None and (
                identity[0] <= previous[0] or identity[1] <= previous[1]
            ):
                dropped += 1
                continue
            previous = identity
            received = time.monotonic()
            stamp = ros.node.get_clock().now().to_msg()
            action = retargeter.retarget(frame)
            elapsed = time.monotonic() - received
            solve_times.append(elapsed)
            if elapsed >= 0.1:
                dropped += 1
                continue
            message, adjustments = target_message(action, stamp)
            if adjustments:
                limited_frames += 1
                if time.monotonic() - last_limit_report >= 2:
                    print(
                        json.dumps(
                            {"event": "v4_target_limited", "adjustments": adjustments}
                        ),
                        flush=True,
                    )
                    last_limit_report = time.monotonic()
            publisher.publish(message)
            published += 1
            if time.monotonic() - report >= 2:
                print(
                    json.dumps(
                        {
                            "published": published,
                            "dropped": dropped,
                            "limited_frames": limited_frames,
                            "read_timeouts": read_timeouts,
                            "max_frame_gap_ms": round(max_frame_gap_s * 1000, 1),
                            "rate_hz": round(published / (time.monotonic() - start), 1),
                            "solve_p95_ms": round(
                                float(np.percentile(solve_times, 95)) * 1000, 1
                            ),
                        }
                    ),
                    flush=True,
                )
                solve_times.clear()
                report = time.monotonic()
        if not published:
            raise TimeoutError("no valid left Manus/V4 input was published")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True)
    parser.add_argument(
        "--seconds", type=float, default=0, help="zero runs until Ctrl-C"
    )
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 0:
        parser.error("seconds must be finite and nonnegative")
    try:
        run(json.loads(Path(args.settings).read_text()), args.seconds)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

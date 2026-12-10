"""Actuate every Sharpa/G20 control against independent native joint feedback."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import traceback


def bounded_target(current, lower, upper, unit):
    values = (current, lower, upper)
    if not all(math.isfinite(value) for value in values) or lower >= upper:
        raise ValueError("Invalid finite joint state/limits")
    if unit == "count":
        if current != int(current) or (lower, upper) != (0.0, 255.0):
            raise ValueError("G20 requires integer 0..255 public counts")
        delta = 20
    elif unit == "rad":
        delta = 0.15
    else:
        raise ValueError(f"Unsupported hand command unit: {unit}")
    target = current + delta if current + delta <= upper else current - delta
    if not lower <= target <= upper or not lower - 1e-6 <= current <= upper + 1e-6:
        raise ValueError("No legal meaningful actuation within declared joint limits")
    return int(target) if unit == "count" else target


def verify_motion(before_ns, after_ns, before, after, target):
    if after_ns <= before_ns or before_ns <= 0:
        raise ValueError("Native feedback must have fresh positive source timestamps")
    if not all(math.isfinite(value) for value in (before, after, target)):
        raise ValueError("Non-finite native motion retained and rejected")
    movement, requested, error = after - before, target - before, abs(after - target)
    if (
        requested == 0
        or movement * requested <= 0
        or abs(movement) < abs(requested) * 0.5
        or error > 0.03
    ):
        raise ValueError(
            f"Native motion disagrees: delta={movement}, request={requested}, error={error}"
        )
    return {"native_delta_rad": movement, "native_error_rad": error}


def hand_controls():
    """The fixed Sharpa/G20 hand groups as {group: (public joints, unit)}."""
    from lia_robots.robots.devices import G20Slots, sharpa

    return {
        group: (codec.joints, codec.unit)
        for group, codec in (
            ("left_hand", sharpa("left")),
            ("right_hand", G20Slots("right")),
        )
    }


def verify_coverage(records, groups):
    if tuple(len(names) for names, _ in groups.values()) != (22, 16):
        raise ValueError("Expected fixed left Sharpa22/right G20-16 assembly")
    for group, (names, unit) in groups.items():
        rows = [row for row in records if row["group"] == group]
        actual = [row["joint"] for row in rows]
        if len(actual) != len(set(actual)) or set(actual) != set(names):
            raise ValueError(f"Incomplete or duplicate native hand coverage: {group}")
        if any(row["status"] != "reached" or row["unit"] != unit for row in rows):
            raise ValueError(f"Invalid actuation status/unit: {group}")
    if len(records) != 38:
        raise ValueError("Unexpected actuation outside the fixed 38 hand controls")
    return {group: list(names) for group, (names, _) in groups.items()}


def validate(config_file, output):
    import numpy as np
    from inspect_robots.scene import Scene
    import yaml
    from lia_robots.robots.devices import G20_SLOTS
    from .robots import load_device_protocol, load_robot_model, robot_module
    from .validate import NativeFeedback, track

    output.mkdir(parents=True, exist_ok=True)
    path = output / "validation.json"
    if path.exists():
        raise ValueError("Use a fresh output directory to preserve earlier evidence")
    name = yaml.safe_load(config_file.read_text())["robot_type"]
    if name != "franka_lsharpa_rg20":
        raise ValueError("This supplemental native gate is specific to Sharpa/G20")
    module = robot_module(name)
    config = module.config(str(config_file))
    if not config.use_sim_time:
        raise ValueError("Native acceptance requires use_sim_time")
    model = load_robot_model(name)
    protocol = load_device_protocol(name, model)
    embodiment = module.franka_lsharpa_rg20(str(config_file), control_hz=10.0)
    labels = embodiment.info.action_space.semantics.dim_labels
    low, high = embodiment.info.action_space.low, embodiment.info.action_space.high
    groups = hand_controls()
    report = {
        "robot_type": name,
        "robot_id": config.robot_id,
        "status": "running",
        "scope": "all_38_independent_hand_controls_native_actuation",
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
        "model_digest": embodiment.model.digest,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "robot_config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
        "feedback_source": "/joint_states (native ros2_control)",
        "tolerances": {"native_error_rad": 0.03, "minimum_motion_fraction": 0.5},
        "actuation": [],
    }

    def save():
        path.write_text(json.dumps(report, indent=2))

    save()
    try:
        with NativeFeedback() as native:
            observation = embodiment.reset(
                Scene("validate_hands", "Actuate every hand control")
            )
            for group, (names, unit) in groups.items():
                for member, joint in enumerate(names):
                    index = labels.index(joint)
                    target = np.clip(observation.state["joint_pos"], low, high)
                    target[index] = bounded_target(
                        float(target[index]), low[index], high[index], unit
                    )
                    before_ns, before = native.latest()
                    physical_joint = protocol.hand_names[group][member]
                    expected, wire = float(target[index]), None
                    if unit == "count":
                        wire = [0.0] * 20
                        for value, (slot, _) in zip(
                            target[[labels.index(item) for item in names]],
                            G20_SLOTS,
                            strict=True,
                        ):
                            wire[slot] = float(value)
                        expected = protocol.g20_command(wire)[member]
                    row = {
                        "group": group,
                        "joint": joint,
                        "unit": unit,
                        "target": float(target[index]),
                        "native_joint": physical_joint,
                        "native_target_rad": expected,
                        "before_time_ns": before_ns,
                        "native_before_rad": before[physical_joint],
                        "raw_before_positions_rad": before,
                        "wire_slots": wire,
                        "status": "stepping",
                    }
                    report["actuation"].append(row)
                    save()
                    observation, after_ns, after = track(
                        embodiment, native, target, physical_joint, expected
                    )
                    row.update(
                        after_time_ns=after_ns,
                        native_after_rad=after[physical_joint],
                        raw_after_positions_rad=after,
                    )
                    row.update(
                        verify_motion(
                            before_ns,
                            after_ns,
                            before[physical_joint],
                            after[physical_joint],
                            expected,
                        ),
                        status="reached",
                    )
                    save()
                    print(
                        f"NATIVE_HAND {group}/{joint}: error={row['native_error_rad']:.7f} rad",
                        flush=True,
                    )
            report["hand_joint_coverage"] = verify_coverage(report["actuation"], groups)
            report["native_samples"] = len(native.samples)
        report["status"] = "passed"
    except BaseException as error:
        report.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        save()
        raise
    finally:
        embodiment.close()
    save()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        validate(args.robot_config, args.output)
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

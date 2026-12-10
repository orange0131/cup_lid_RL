"""Bounded native acceptance of a running UR5e or UR10e Isaac profile.

Requires simulator runtime and native frame evidence; never starts Isaac.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

from .validate_robots import (
    AcceptanceFailure,
    FrozenOracle,
    NativeFeedback,
    acceptance_manifest,
    pose_error,
    require_control_refusal,
)

JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
MOTION_RAD = 0.06
GOAL_TOLERANCE_RAD = 0.03
STOP_TOLERANCE_RAD = 0.01
FK_TRANSLATION_M = 0.0002
FK_ROTATION_RAD = 0.002
WALL_TIMEOUT_S = 30.0


def bounded_target(current, lower, upper, delta=MOTION_RAD):
    if (
        any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in (current, lower, upper, delta)
        )
        or delta <= 0
        or not lower <= current <= upper
    ):
        raise AcceptanceFailure("Invalid measured position, limits or motion magnitude")
    for target in (current + delta, current - delta):
        if lower <= target <= upper:
            return target
    raise AcceptanceFailure("No meaningful UR motion fits the declared joint limits")


def native_positions(sample):
    positions = sample["positions"]
    if (
        set(positions) != set(JOINTS)
        or any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in positions.values()
        )
        or any(
            type(sample[key]) is not int or sample[key] < 0
            for key in ("sequence", "epoch", "source_time_ns")
        )
        or sample["sequence"] == 0
        or sample["source_time_ns"] == 0
    ):
        raise AcceptanceFailure(
            "Native UR evidence must contain six finite named joints and positive source time"
        )
    return positions


def verify_motion(before, after, targets):
    first, last = native_positions(before), native_positions(after)
    if (
        after["epoch"] != before["epoch"]
        or after["sequence"] <= before["sequence"]
        or after["source_time_ns"] <= before["source_time_ns"]
    ):
        raise AcceptanceFailure(
            "UR motion lacks fresh native feedback in the same source epoch"
        )
    if not targets or not set(targets) <= set(JOINTS):
        raise AcceptanceFailure("UR motion targets must name known joints")
    result = {}
    for joint, target in targets.items():
        if not math.isfinite(target):
            raise AcceptanceFailure("UR motion target must be finite")
        requested, movement = target - first[joint], last[joint] - first[joint]
        error = abs(last[joint] - target)
        result[joint] = {
            "requested_rad": requested,
            "measured_delta_rad": movement,
            "error_rad": error,
        }
        if (
            abs(requested) < 0.005
            or requested * movement <= 0
            or abs(movement) < abs(requested) * 0.5
            or error > GOAL_TOLERANCE_RAD
        ):
            raise AcceptanceFailure(
                f"Native UR motion disagrees for {joint}: {result[joint]}"
            )
    return result


def verify_stop(samples, *, hold_s=0.5):
    if len(samples) < 2:
        raise AcceptanceFailure("Confirmed stop requires multiple native samples")
    positions = [native_positions(sample) for sample in samples]
    if len({sample["epoch"] for sample in samples}) != 1 or any(
        right["sequence"] <= left["sequence"]
        or right["source_time_ns"] <= left["source_time_ns"]
        for left, right in zip(samples, samples[1:])
    ):
        raise AcceptanceFailure("Stop evidence must advance within one source epoch")
    elapsed = (samples[-1]["source_time_ns"] - samples[0]["source_time_ns"]) / 1e9
    if elapsed < hold_s:
        raise AcceptanceFailure("Native stop observation interval is incomplete")
    excursions = {
        joint: max(row[joint] for row in positions)
        - min(row[joint] for row in positions)
        for joint in JOINTS
    }
    if max(excursions.values()) > STOP_TOLERANCE_RAD:
        raise AcceptanceFailure(
            f"Native UR continued moving after confirmed stop: {excursions}"
        )
    return {
        "source_duration_s": elapsed,
        "excursion_rad": excursions,
        "first_sequence": samples[0]["sequence"],
        "last_sequence": samples[-1]["sequence"],
    }


def verify_reset(before, after):
    native_positions(before)
    native_positions(after)
    if after["sequence"] <= before["sequence"] or after["epoch"] <= before["epoch"]:
        raise AcceptanceFailure(
            "Reset lacks independent native source-clock rewind evidence"
        )
    return {
        "before_sequence": before["sequence"],
        "after_sequence": after["sequence"],
        "before_epoch": before["epoch"],
        "after_epoch": after["epoch"],
        "before_source_time_ns": before["source_time_ns"],
        "after_source_time_ns": after["source_time_ns"],
    }


def verify_profile(config, description, runtime, ready, domain):
    if (
        config.name not in ("ur5e", "ur10e")
        or not config.use_sim_time
        or not config.camera.enabled
        or tuple(joint.name for joint in description.joints) != JOINTS
        or any(joint.unit != "rad" for joint in description.joints)
        or set(description.groups) != {"arm"}
        or description.optional_planning_backends
    ):
        raise AcceptanceFailure(
            "Expected the existing six-joint simulated UR profile with RGB and no verified planners"
        )
    matches = [
        item for item in runtime["robots"] if item["robot_id"] == config.robot_id
    ]
    if (
        runtime.get("ros_domain_id") != domain
        or len(matches) != 1
        or matches[0]["robot_type"] != config.name
        or matches[0]["config"] != asdict(config)
        or ready.get("robot_ids") != [config.robot_id]
        or runtime.get("clock_source") != "isaac_physics"
        or runtime.get("backend") != "PhysX"
    ):
        raise AcceptanceFailure(
            "Simulator runtime, ready marker, domain or resolved UR config does not match"
        )


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fresh(native):
    return native.latest(
        after_sequence=native.latest()["sequence"], timeout_s=WALL_TIMEOUT_S
    )


def _stationary(native):
    first = _fresh(native)
    latest = first
    deadline = time.monotonic() + WALL_TIMEOUT_S
    while (latest["source_time_ns"] - first["source_time_ns"]) / 1e9 < 0.5:
        if time.monotonic() >= deadline:
            raise AcceptanceFailure(
                "Source clock did not advance during native stop verification"
            )
        latest = native.latest(
            after_sequence=latest["sequence"],
            timeout_s=min(5.0, deadline - time.monotonic()),
        )
        if latest["epoch"] != first["epoch"]:
            raise AcceptanceFailure("Unexpected source rewind while checking stop")
    samples = [first, *native.since(first["sequence"])]
    return verify_stop(samples)


def _partial_motion(native, before, targets, handle):
    latest = before
    deadline = time.monotonic() + WALL_TIMEOUT_S
    while time.monotonic() < deadline:
        latest = native.latest(
            after_sequence=latest["sequence"],
            timeout_s=min(5.0, deadline - time.monotonic()),
        )
        positions = native_positions(latest)
        if latest["epoch"] != before["epoch"]:
            raise AcceptanceFailure("Source rewind during active command")
        if any(
            abs(positions[joint] - before["positions"][joint]) >= 0.005
            for joint in targets
        ):
            if handle.done:
                raise AcceptanceFailure(
                    "Command completed before active cancellation/isolation was exercised"
                )
            return latest
    raise AcceptanceFailure("No independent native partial motion before wall deadline")


def _action(robot, joints=JOINTS, *, delta=MOTION_RAD, duration_s=1.0):
    from lia_robots import RobotAction

    state = robot.observe()
    specs = {joint.name: joint for joint in robot.describe().joints}
    targets = {
        name: bounded_target(
            state.positions[name], specs[name].lower, specs[name].upper, delta
        )
        for name in joints
    }
    return RobotAction("arm", targets, "rad", duration_s=duration_s, timeout_s=20.0)


def _motion(robot, native, record, *, joints=JOINTS, label="motion"):
    action = _action(robot, joints)
    before = _fresh(native)
    row = {
        "phase": label,
        "action": asdict(action),
        "targets_rad": dict(action.positions),
        "before": before,
    }
    record(row)
    handle = robot.submit(action)
    row["command_id"] = handle.command_id
    result = handle.wait(timeout_s=22.0)
    row["result"] = asdict(result)
    after = _fresh(native)
    row["after"] = after
    record()
    if result.status != "succeeded":
        raise AcceptanceFailure(f"UR action failed: {result.status}: {result.message}")
    row["verified_motion"] = verify_motion(before, after, action.positions)
    record()
    return row


def _cameras(robot, output, label):
    import numpy as np

    observation = robot.observe()
    samples = {
        name: sample
        for name, sample in observation.samples.items()
        if name.startswith("camera.")
    }
    if set(samples) != {"camera.overview"}:
        raise AcceptanceFailure("Required UR overview RGB stream is missing")
    records = {}
    for name, sample in samples.items():
        frame = sample.payload
        channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(frame.encoding)
        if (
            channels is None
            or frame.width <= 0
            or frame.height <= 0
            or frame.step < frame.width * channels
            or len(frame.data) != frame.height * frame.step
            or sample.source_time_ns <= 0
            or sample.clock_id != observation.clock_id
        ):
            raise AcceptanceFailure(
                "UR RGB dimensions, encoding, payload or timestamps are invalid"
            )
        rows = np.frombuffer(frame.data, dtype=np.uint8).reshape(
            frame.height, frame.step
        )
        pixels = rows[:, : frame.width * channels].reshape(
            frame.height, frame.width, channels
        )[:, :, :3]
        spatial_std = float(np.sqrt(pixels.var(axis=(0, 1)).mean()))
        if spatial_std < 1.0:
            raise AcceptanceFailure(
                "UR overview camera supplied no nonuniform RGB evidence"
            )
        path = output / f"{label}-overview.raw"
        path.write_bytes(frame.data)
        records[name] = {
            "source_time_ns": sample.source_time_ns,
            "clock_id": sample.clock_id,
            "width": frame.width,
            "height": frame.height,
            "step": frame.step,
            "encoding": frame.encoding,
            "rgb_spatial_std": spatial_std,
            "artifact": str(path.resolve()),
            "sha256": _sha(path),
        }
    return records


def _fk(robot, oracle, name):
    from lia_robots import FKRequest

    snapshot = oracle.snapshot(name)
    measured = native_positions(snapshot["native_joint_sample"])
    model = robot.kinematics.model
    frame = model.tcp_frames["arm"]
    computed = robot.fk(
        FKRequest(robot.configuration(measured), (frame,), model.root_frame)
    ).poses[frame]
    actual = oracle.relative_pose(snapshot, frame, model.root_frame)
    translation, rotation = pose_error(computed, actual)
    result = {
        "snapshot": snapshot["artifact"],
        "tcp": frame,
        "reference": model.root_frame,
        "computed": asdict(computed),
        "native": actual,
        "translation_error_m": translation,
        "rotation_error_rad": rotation,
    }
    if translation > FK_TRANSLATION_M or rotation > FK_ROTATION_RAD:
        raise AcceptanceFailure(f"UR TCP FK disagrees with native body pose: {result}")
    return result


def _reset(robot, control, native, seed):
    from inspect_robots.scene import Scene
    from .episode import episode_setup

    before = _fresh(native)
    episode_setup(control).prepare(
        robot, Scene("ur-reset", "Reset the native UR profile"), seed=seed
    )
    after = _fresh(native)
    evidence = verify_reset(before, after)
    evidence.update(seed=seed, before=before, after=after)
    return evidence


def _inspect(robot, control, native, output, seed):
    import numpy as np
    from inspect_robots.conformance import assert_embodiment_conformant
    from inspect_robots.eval import eval as evaluate
    from inspect_robots.policy import PolicyConfig, PolicyInfo
    from inspect_robots.scene import Scene
    from inspect_robots.scorer import Score
    from inspect_robots.task import Task
    from inspect_robots.types import Action, ActionChunk
    from lia_robots.core.episode import EpisodeSetup
    from .episode import episode_setup

    name = robot.describe().robot_type
    adapter = getattr(
        importlib.import_module("lia_robots." + name + ".embodiment"),
        {"ur5e": "UR5eEmbodiment", "ur10e": "UR10eEmbodiment"}[name],
    )
    setup, resets, scores, targets = episode_setup(control), [], [], {}
    specs = {joint.name: joint for joint in robot.describe().joints}

    def prepare(body, scene, *, seed=None):
        before = _fresh(native)
        setup.prepare(body, scene, seed=seed)
        after = _fresh(native)
        resets.append(
            {
                "before": before,
                "after": after,
                "seed": seed,
                "rewind": verify_reset(before, after),
            }
        )

    class NativeMotion:
        name = "six_native_ur_joints_moved"

        def __call__(self, trial, scene):
            after = _fresh(native)
            try:
                checked = verify_motion(resets[-1]["after"], after, targets)
                if set(checked) != set(JOINTS):
                    raise AcceptanceFailure(
                        "Inspect did not request all six native UR joints"
                    )
                scores.append({"value": 1.0, "motion": checked, "after": after})
            except AcceptanceFailure as error:
                scores.append({"value": 0.0, "error": str(error), "after": after})
            return Score(value=scores[-1]["value"])

    class Move:
        config = PolicyConfig()

        def __init__(self, info):
            self.info = PolicyInfo(
                "measured_ur_motion", info.action_space, info.observation_space
            )

        def reset(self, scene):
            targets.clear()

        def act(self, observation):
            values = observation.state["joint_position"]
            targets.update(
                {
                    name: bounded_target(
                        float(value), specs[name].lower, specs[name].upper, 0.04
                    )
                    for name, value in zip(JOINTS, values, strict=True)
                }
            )
            return ActionChunk((Action(np.array([targets[name] for name in JOINTS])),))

    body = adapter(
        robot,
        control_hz=1.0,
        prepare_scene=EpisodeSetup(
            prepare, is_simulated=setup.is_simulated, capabilities=setup.capabilities
        ),
    )
    try:
        assert_embodiment_conformant(body.info)
        logs = evaluate(
            Task(
                "native_ur_motion",
                [Scene("move", "Move all six UR joints")],
                NativeMotion(),
                max_steps=1,
            ),
            Move(body.info),
            body,
            log_dir=str(output),
            seed=seed,
            fail_on_error=True,
            store_frames=True,
        )
        paths = []
        for path in output.rglob("*.json"):
            if path.name.endswith(".live.json"):
                continue
            value = json.loads(path.read_text())
            if value.get("version") == 1 and "eval" in value and "samples" in value:
                paths.append(path)
        if (
            len(logs) != 1
            or logs[0].status != "success"
            or logs[0].stats.total_steps != 1
            or len(scores) != 1
            or scores[0]["value"] != 1.0
            or not paths
            or len(resets) != 1
        ):
            raise AcceptanceFailure(
                f"Inspect actual-motion scoring/log gate failed: {scores}"
            )
        return {
            "status": logs[0].status,
            "steps": logs[0].stats.total_steps,
            "scores": scores,
            "resets": resets,
            "targets_rad": targets,
            "capabilities": sorted(body.info.capabilities),
            "logs": {str(path.resolve()): _sha(path) for path in paths},
        }
    finally:
        body.close()


def _daemon(robot, control, native, record, output, seed):
    from lia_robots import (
        ClientConfig,
        DaemonConfig,
        RobotClient,
        RobotDaemon,
        create_robot,
    )

    robot.close()
    result = {"phase": "daemon", "checks": {}}
    record(result)
    with RobotDaemon(robot, DaemonConfig(endpoint="tcp://127.0.0.1:0")) as daemon:

        def client(control=False):
            return RobotClient(
                ClientConfig(
                    daemon.endpoint,
                    robot.config.robot_id,
                    robot.config.name,
                    control=control,
                    request_timeout_s=10.0,
                )
            )

        with ExitStack() as stack:
            reader = stack.enter_context(client())
            controller = stack.enter_context(client(True))
            if reader.describe() != robot.describe():
                raise AcceptanceFailure("Daemon changed UR description")
            result["checks"]["exclusive_controller"] = require_control_refusal(
                client(True)
            )
            result["checks"]["device_lease"] = require_control_refusal(
                create_robot(robot.config),
                device_identities=(
                    f"device:{robot.config.device_id}",
                    f"ros-control:{os.environ.get('ROS_DOMAIN_ID', '0')}:{robot.config.namespace}/arm_controller/follow_joint_trajectory",
                ),
            )
            try:
                reader.submit(_action(controller, (JOINTS[0],)))
            except PermissionError:
                result["checks"]["reader_write_refused"] = True
            else:
                raise AcceptanceFailure("Daemon reader was allowed to actuate")
            subscription = stack.enter_context(
                reader.subscribe_stream("joint_states.arm", capacity=4)
            )
            first, second = subscription.read(10.0), subscription.read(10.0)
            if second.source_time_ns <= first.source_time_ns:
                raise AcceptanceFailure("Daemon stream timestamps did not advance")
            action = _action(controller, (JOINTS[0],), duration_s=4.0)
            before = _fresh(native)
            handle = controller.submit(action)
            partial = _partial_motion(native, before, action.positions, handle)
            reader.close()
            completion = handle.wait(22.0)
            after = _fresh(native)
            if completion.status != "succeeded":
                raise AcceptanceFailure(
                    "Closing a reader interrupted UR controller execution"
                )
            result["checks"]["reader_close_continuity"] = {
                "action": asdict(action),
                "command_id": handle.command_id,
                "result": asdict(completion),
                "before": before,
                "partial": partial,
                "after": after,
                "motion": verify_motion(before, after, action.positions),
            }
            action = _action(controller, (JOINTS[0],), delta=0.2, duration_s=4.0)
            before = _fresh(native)
            handle = controller.submit(action)
            partial = _partial_motion(native, before, action.positions, handle)
            controller.close()
            result["checks"]["controller_close_stop"] = {
                "action": asdict(action),
                "command_id": handle.command_id,
                "before": before,
                "partial": partial,
                "stop": _stationary(native),
            }
            replacement = stack.enter_context(client(True))
            _motion(
                replacement,
                native,
                record,
                joints=(JOINTS[0],),
                label="daemon-reconnection-motion",
            )
            result["checks"]["inspect"] = _inspect(
                replacement, control, native, output / "inspect-daemon", seed
            )
    with robot:
        result["checks"]["native_reconnect"] = dict(robot.observe().positions)
    record()
    return result


def validate(config_file, sim_output, output, *, seed=42):
    import yaml
    from lia_robots import create_robot, load_robot_config
    from simulation_interfaces.msg import SimulationState
    from .control import SceneControl

    config_file, sim_output, output = Path(config_file), Path(sim_output), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a fresh empty acceptance output directory")
    report = {
        "status": "running",
        "argv": sys.argv,
        "cases": [],
        "seed": seed,
        "robot_config": str(config_file.resolve()),
        "sim_output": str(sim_output.resolve()),
        "source_sha256": _sha(__file__),
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
        "tolerances": {
            "motion_rad": MOTION_RAD,
            "goal_rad": GOAL_TOLERANCE_RAD,
            "stop_rad": STOP_TOLERANCE_RAD,
            "fk_translation_m": FK_TRANSLATION_M,
            "fk_rotation_rad": FK_ROTATION_RAD,
        },
        "scope": "UR native motion, feedback, TCP FK, RGB, reset, stop, daemon and Inspect; no collision planner gate",
    }

    def save(item=None):
        if item is not None:
            report["cases"].append(item)
            print(f"UR_ACCEPTANCE {item['phase']}", flush=True)
        temporary = output / "acceptance.json.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(output / "acceptance.json")

    save()
    robot = native = None
    try:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise AcceptanceFailure("seed must be an integer in [0, 2**32)")
        name = yaml.safe_load(config_file.read_text())["name"]
        if name not in ("ur5e", "ur10e"):
            raise AcceptanceFailure(
                "This acceptance command supports only UR5e and UR10e"
            )
        config = load_robot_config(name, config_file=config_file)
        robot = create_robot(config)
        runtime = json.loads((sim_output / "runtime.json").read_text())
        ready = json.loads((sim_output / "ready.json").read_text())
        verify_profile(
            config, robot.describe(), runtime, ready, report["ros_domain_id"]
        )
        frame_path = sim_output / "robots" / config.robot_id / "native-frames.json"
        if not frame_path.is_file():
            raise AcceptanceFailure(
                f"Missing native frame evidence for TCP FK: {frame_path}; export before physics starts"
            )
        frames = json.loads(frame_path.read_text())
        report.update(
            robot_type=name,
            robot_id=config.robot_id,
            manifest=acceptance_manifest(
                config_file, sim_output, robot.describe(), frames
            ),
            feedback_topic=config.namespace + "/joint_states",
            resolved_config=asdict(config),
        )
        save()
        with ExitStack() as connections:
            control = SceneControl(timeout_s=WALL_TIMEOUT_S)
            connections.callback(control.close)
            control.__enter__()
            native = NativeFeedback(
                output / "native-joints.jsonl", topic=config.namespace + "/joint_states"
            )
            connections.callback(native.file.close)
            connections.callback(native.invalid_file.close)
            connections.callback(native.close)
            native.__enter__()
            oracle = FrozenOracle(
                control, native, frames, robot.kinematics.model.urdf_path, output
            )
            with robot:
                native_positions(_fresh(native))
                save(
                    {
                        "phase": "rgb-initial",
                        "cameras": _cameras(robot, output, "initial"),
                    }
                )
                _stationary(native)
                save(
                    {
                        "phase": "tcp-fk-initial",
                        "result": _fk(robot, oracle, "ur-initial"),
                    }
                )
                for joint in JOINTS:
                    _motion(
                        robot, native, save, joints=(joint,), label="six-joint-motion"
                    )
                _stationary(native)
                save(
                    {"phase": "tcp-fk-moved", "result": _fk(robot, oracle, "ur-moved")}
                )
                action = _action(robot, (JOINTS[0],), delta=0.2, duration_s=4.0)
                before = _fresh(native)
                handle = robot.submit(action)
                partial = _partial_motion(native, before, action.positions, handle)
                handle.cancel()
                result = handle.wait(22.0)
                row = {
                    "phase": "cancel",
                    "action": asdict(action),
                    "command_id": handle.command_id,
                    "before": before,
                    "partial": partial,
                    "result": asdict(result),
                }
                save(row)
                if result.status != "cancelled":
                    raise AcceptanceFailure(
                        "UR controller did not confirm requested cancellation"
                    )
                row["stop"] = _stationary(native)
                save()
                control.set_state(SimulationState.STATE_PAUSED)
                try:
                    paused = native.quiescent()
                    try:
                        native.latest(after_sequence=paused["sequence"], timeout_s=0.25)
                    except TimeoutError:
                        pass
                    else:
                        raise AcceptanceFailure("Native feedback advanced while paused")
                    control.step(4)
                    stepped = native.latest(
                        after_sequence=paused["sequence"], timeout_s=10.0
                    )
                    if stepped["source_time_ns"] <= paused["source_time_ns"]:
                        raise AcceptanceFailure(
                            "Native source clock did not advance on manual step"
                        )
                    save({"phase": "pause-step", "before": paused, "after": stepped})
                finally:
                    control.set_state(SimulationState.STATE_PLAYING)
                resets = [_reset(robot, control, native, seed) for _ in range(2)]
                repeat = {
                    joint: abs(
                        resets[1]["after"]["positions"][joint]
                        - resets[0]["after"]["positions"][joint]
                    )
                    for joint in JOINTS
                }
                save(
                    {
                        "phase": "reset-repeat",
                        "resets": resets,
                        "repeat_error_rad": repeat,
                    }
                )
                if max(repeat.values()) > GOAL_TOLERANCE_RAD:
                    raise AcceptanceFailure(
                        "Repeated seed did not reproduce native UR state"
                    )
                save(
                    {"phase": "rgb-reset", "cameras": _cameras(robot, output, "reset")}
                )
                save(
                    {
                        "phase": "inspect-native",
                        "result": _inspect(
                            robot, control, native, output / "inspect-native", seed
                        ),
                    }
                )
            _daemon(robot, control, native, save, output, seed)
            report["native_sample_journal"] = native.journal_evidence()
        report["status"] = "passed"
    except BaseException as error:
        report.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        try:
            if robot is not None:
                robot.close()
        except BaseException as error:
            report.update(
                status="failed", cleanup_error=f"{type(error).__name__}: {error}"
            )
            raise
        finally:
            if native is not None:
                report["native_sample_journal"] = native.journal_evidence()
            save()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--sim-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        validate(args.robot_config, args.sim_output, args.output, seed=args.seed)
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

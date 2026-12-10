"""Independent acceptance of a running native Isaac fixed robot assembly.

Run in the robot/ROS environment, with --sim-output pointing at the simulator's
output directory. This command does not start Isaac. Raw /joint_states and
GetEntityState body poses are the oracle; tested FK is never used to create a
target or a source-frame offset. The default run requires RGB and Inspect.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np

_HARNESS_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class AcceptanceFailure(RuntimeError):
    """A missing or disagreeing measurement, never an implicit skipped check."""


@dataclass(frozen=True)
class Tolerances:
    # Declared before measurement: USD float transforms, native controller goal
    # tolerance and codec quantization have separate budgets. No runtime fitting.
    fk_translation_m: float = 0.0002
    fk_rotation_rad: float = 0.002
    native_joint_rad: float = 0.03
    mimic_rad: float = 0.01
    ik_translation_m: float = 0.003
    ik_rotation_rad: float = 0.025
    finger_translation_m: float = 0.002
    tracking_joint_rad: float = 0.04
    stop_joint_rad: float = 0.01
    import_translation_m: float = 0.00001
    import_rotation_rad: float = 0.0001
    native_limit_rad: float = 0.000001
    finger_rank_singular_m_per_rad: float = 0.000001
    partial_motion_rad: float = 0.005
    # Static snapshots allow at most the FK rotation budget over this window:
    # .01 rad/s * .2 s == .002 rad. Both clocks bound settling independently.
    settle_velocity_rad_s: float = 0.01
    settle_hold_s: float = 0.2
    settle_source_timeout_s: float = 5.0
    settle_wall_timeout_s: float = 30.0


def _json(value):
    if is_dataclass(value):
        return {key: _json(item) for key, item in vars(value).items()}
    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        return [_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    return value


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Evidence:
    """Persist every check and its partial evidence even if a later check fails."""

    def __init__(self, output, manifest, tolerances):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.report = {
            "status": "running",
            "manifest": _json(manifest),
            "tolerances": asdict(tolerances),
            "checks": {},
        }
        self.current = None
        self.flush()

    def flush(self):
        _write(self.output / "acceptance.json", self.report)

    @contextmanager
    def case(self, name, *, required=True):
        if name in self.report["checks"]:
            raise AcceptanceFailure(f"Duplicate acceptance check: {name}")
        self.current = name
        item = self.report["checks"][name] = {
            "status": "running",
            "required": required,
            "wall_start_ns": time.time_ns(),
            "records": [],
        }
        self.flush()
        try:
            yield item
        except BaseException as error:
            item.update(
                status="failed", error=str(error), error_type=type(error).__name__
            )
            raise
        else:
            item["status"] = "passed"
        finally:
            item["wall_end_ns"] = time.time_ns()
            self.current = None
            self.flush()

    def record(self, kind, value):
        if self.current is None:
            raise RuntimeError("Evidence record must belong to an acceptance case")
        self.report["checks"][self.current]["records"].append(
            {"kind": kind, "data": _json(value)}
        )
        self.flush()

    def finish(self, required):
        self.report["missing_checks"] = sorted(
            set(required) - self.report["checks"].keys()
        )
        self.report["status"] = (
            "passed"
            if not self.report["missing_checks"]
            and all(
                item["status"] == "passed"
                for item in self.report["checks"].values()
                if item["required"]
            )
            else "failed"
        )
        self.flush()
        return self.report


def _rigid(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not (
            np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
            and np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            and abs(np.linalg.det(matrix[:3, :3]) - 1) < 1e-5
        )
    ):
        raise AcceptanceFailure(
            "Native import transform must be a finite rigid transform"
        )
    return matrix


def _origin(element):
    from scipy.spatial.transform import Rotation

    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = [float(x) for x in element.get("xyz", "0 0 0").split()]
        matrix[:3, :3] = Rotation.from_euler(
            "xyz", [float(x) for x in element.get("rpy", "0 0 0").split()]
        ).as_matrix()
    return _rigid(matrix)


def _urdf(path):
    root = ET.parse(path).getroot()
    links = [link.get("name") for link in root.findall("link")]
    if not links or len(links) != len(set(links)):
        raise AcceptanceFailure("Source URDF has missing/duplicate links")
    parents = {}
    for joint in root.findall("joint"):
        child, parent = (
            joint.find("child").get("link"),
            joint.find("parent").get("link"),
        )
        if child in parents or child not in links or parent not in links:
            raise AcceptanceFailure("Source URDF has an invalid parent tree")
        parents[child] = (parent, joint)
    roots = set(links) - parents.keys()
    if len(roots) != 1:
        raise AcceptanceFailure(f"Source URDF requires one root: {sorted(roots)}")
    return root, links, parents, roots.pop()


def urdf_zero_frames(path):
    """Static source joint origins, only for measuring the import frame change.

    These are the authored URDF rest coordinates before physics initializes any
    joint state. This function never accepts measured q or calls robot FK/IK.
    Runtime poses always come from native body measurements plus fixed offsets.
    """
    _, links, parents, root = _urdf(path)
    transforms = {root: np.eye(4)}
    pending = set(links) - {root}
    while pending:
        ready = [link for link in pending if parents[link][0] in transforms]
        if not ready:
            raise AcceptanceFailure("Source URDF contains a disconnected/cyclic chain")
        for link in ready:
            parent, joint = parents[link]
            transforms[link] = transforms[parent] @ _origin(joint.find("origin"))
            pending.remove(link)
    return transforms


def source_frame_mapping(urdf_path, world_from_assembly, native_frames):
    """T_native_source from actual imported zero-state frames and source origins.

    A missing fixed frame can follow its retained native ancestor. A missing
    movable frame is a hard failure: no measured degree of freedom is invented.
    """
    _, links, parents, root = _urdf(urdf_path)
    source = urdf_zero_frames(urdf_path)
    world_from_assembly = _rigid(world_from_assembly)
    for _, matrix in native_frames.values():
        _rigid(matrix)
    mapping = {}
    for link in links:
        retained, collapsed = link, []
        while retained not in native_frames:
            if retained == root:
                raise AcceptanceFailure(f"Missing native source root link: {root}")
            parent, joint = parents[retained]
            if joint.get("type") != "fixed":
                raise AcceptanceFailure(
                    f"Missing native movable source link: {retained}"
                )
            collapsed.append(retained)
            retained = parent
        native_path, world_from_native = native_frames[retained]
        correction = (
            np.linalg.inv(world_from_native) @ world_from_assembly @ source[link]
        )
        mapping[link] = {
            "native_prim": native_path,
            "native_from_source": _rigid(correction).tolist(),
            "authored_world_from_native": _json(world_from_native),
            "source_rest_from_link": source[link].tolist(),
            "collapsed_fixed_chain": collapsed,
        }
    return mapping


def export_native_frames(stage, urdf_path, prim_path, output):
    """Called before physics starts, using USD only; no robot computation imports."""
    from pxr import Gf, UsdGeom, UsdPhysics

    _, links, parents, root = _urdf(urdf_path)
    cache = UsdGeom.XformCache()
    prims = [
        prim
        for prim in stage.Traverse()
        if str(prim.GetPath()).startswith(prim_path + "/")
    ]
    native = {}
    for name in links:
        candidates = [
            prim for prim in prims if prim.GetName() == name and UsdGeom.Xformable(prim)
        ]
        bodies = [prim for prim in candidates if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        candidates = bodies or candidates
        if not bodies and len(candidates) > 1 and name in parents:
            parent = parents[name][0]
            candidates = [
                prim for prim in candidates if prim.GetParent().GetName() == parent
            ]
            if not candidates:
                raise AcceptanceFailure(
                    f"No imported source link {name} under its source parent {parent}"
                )
        if len(candidates) > 1:
            raise AcceptanceFailure(
                f"Ambiguous imported source link {name}: "
                f"{[str(p.GetPath()) for p in candidates]}"
            )
        if candidates:
            prim = candidates[0]
            native[name] = (
                str(prim.GetPath()),
                np.array(cache.GetLocalToWorldTransform(prim), dtype=float).T,
            )
    assembly = np.array(
        cache.GetLocalToWorldTransform(stage.GetPrimAtPath(prim_path))
    ).T
    mapping = source_frame_mapping(urdf_path, assembly, native)
    joint_frames = {}
    for prim in prims:
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        item = {"prim": str(prim.GetPath())}
        for side in (0, 1):
            targets = getattr(joint, f"GetBody{side}Rel")().GetTargets()
            position = getattr(joint, f"GetLocalPos{side}Attr")().Get()
            rotation = getattr(joint, f"GetLocalRot{side}Attr")().Get()
            item[f"body{side}"] = [str(path) for path in targets]
            item[f"local_position{side}_m"] = list(position)
            item[f"local_quaternion{side}_xyzw"] = [
                *rotation.GetImaginary(),
                rotation.GetReal(),
            ]
        joint_frames[prim.GetName()] = item
    for name, entry in mapping.items():
        marker_path = entry["native_prim"] + "/lia_source_frames/" + name
        marker = UsdGeom.Xform.Define(stage, marker_path)
        marker.AddTransformOp().Set(
            Gf.Matrix4d(np.array(entry["native_from_source"]).T.tolist())
        )
        entry["marker_prim"] = marker_path
    evidence = {
        "schema": 1,
        "source_urdf": str(urdf_path),
        "source_urdf_sha256": hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest(),
        "root_frame": root,
        "robot_prim": prim_path,
        "method": "authored USD rest transforms and source URDF joint origins; "
        "immutable body-to-source offsets measured before physics initialization",
        "world_from_assembly_at_import": assembly.tolist(),
        "joint_frame_evidence": joint_frames,
        "links": mapping,
    }
    _write(Path(output) / "native-frames.json", evidence)
    return evidence


def pose_dict(matrix):
    from scipy.spatial.transform import Rotation

    matrix = _rigid(matrix)
    return {
        "translation_m": matrix[:3, 3].tolist(),
        "quaternion_xyzw": Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
    }


def pose_matrix(pose):
    from scipy.spatial.transform import Rotation

    pose = _json(pose)
    quaternion = np.array(pose["quaternion_xyzw"], dtype=float)
    if (
        quaternion.shape != (4,)
        or not np.isfinite(quaternion).all()
        or abs(np.linalg.norm(quaternion) - 1) > 1e-4
    ):
        raise AcceptanceFailure("Native pose quaternion must be normalized and finite")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    matrix[:3, 3] = pose["translation_m"]
    return _rigid(matrix)


def pose_error(first, second):
    from scipy.spatial.transform import Rotation

    a, b = pose_matrix(first), pose_matrix(second)
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(
        Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
    )


def check_coverage(required, seen, source_links, measured_links):
    missing = {
        group: sorted(set(frames) - set(seen.get(group, ())))
        for group, frames in required.items()
        if set(frames) - set(seen.get(group, ()))
    }
    if missing:
        raise AcceptanceFailure(f"Incomplete arm/finger coverage: {missing}")
    missing_links = set(source_links) - set(measured_links)
    if missing_links:
        raise AcceptanceFailure(f"Unmeasured source links: {sorted(missing_links)}")


def validate_frozen_times(joint_time_ns, pose_times):
    if joint_time_ns <= 0 or any(stamp <= 0 for stamp in pose_times.values()):
        raise AcceptanceFailure(
            "Frozen native measurements need a positive source timestamp"
        )
    different = {
        name: stamp for name, stamp in pose_times.items() if stamp != joint_time_ns
    }
    if different:
        raise AcceptanceFailure(
            f"Native pose/joint source time skew: joints={joint_time_ns}, {different}"
        )


def validate_frozen_joint_alignment(raw_positions, body_angles, tolerance_rad):
    """Prove a frozen body state and raw physics feedback describe the same q.

    The playback /clock is published on app updates and can be one render tick
    ahead of native physics feedback. It cannot assign an acquisition timestamp
    to the zero-stamped EntityState response. Every raw native joint must instead
    agree with its measured relative body rotation at the declared float budget.
    """
    missing = set(raw_positions) - body_angles.keys()
    if missing:
        raise AcceptanceFailure(
            f"Native source joint/body alignment missing: {sorted(missing)}"
        )
    errors = {
        name: abs(
            math.atan2(
                math.sin(value - body_angles[name]), math.cos(value - body_angles[name])
            )
        )
        for name, value in raw_positions.items()
    }
    if any(error > tolerance_rad for error in errors.values()):
        raise AcceptanceFailure(
            f"Frozen native joint/body state differs beyond float precision: "
            f"{sorted(errors.items(), key=lambda item: item[1], reverse=True)[:5]}"
        )
    return errors


def check_mimics(relations, measured, tolerance):
    errors = {}
    for name, relation in relations.items():
        reference = relation["joint"]
        if name not in measured or reference not in measured:
            raise AcceptanceFailure(
                f"Native mimic measurement missing: {name}/{reference}"
            )
        expected = measured[reference] * relation.get("multiplier", 1) + relation.get(
            "offset", 0
        )
        errors[name] = abs(measured[name] - expected)
        if errors[name] > tolerance:
            raise AcceptanceFailure(
                f"Native mimic differs: {name}, {errors[name]} > {tolerance} rad"
            )
    return errors


def check_native_home(measured, expected, tolerance_rad):
    if not expected or not set(expected) <= measured.keys():
        raise AcceptanceFailure(
            "Native deployment initial joint evidence is incomplete"
        )
    errors = {name: abs(measured[name] - value) for name, value in expected.items()}
    if any(value > tolerance_rad for value in errors.values()):
        raise AcceptanceFailure(
            "Native state does not match deployment home; reset the scene first: "
            + str(sorted(errors.items(), key=lambda item: item[1], reverse=True)[:5])
        )
    return errors


def check_alternate_seed(measured_start, target, controls, minimum_rad):
    if (
        not controls
        or not set(controls) <= measured_start.keys()
        or not set(controls) <= target.keys()
    ):
        raise AcceptanceFailure("Native alternate seed control evidence is incomplete")
    deltas = {name: abs(measured_start[name] - target[name]) for name in controls}
    if max(deltas.values()) <= minimum_rad:
        raise AcceptanceFailure(
            "Native IK requires a measured alternate seed distinct from its target"
        )
    return deltas


def check_ik_solution_state(description, initial, solution, active):
    """Check the complete public execution contract, including locked controls."""
    specs = {joint.name: joint for joint in description.joints}
    if set(initial.positions) != set(specs) or set(solution.positions) != set(specs):
        raise AcceptanceFailure(
            "IK solution must retain the complete public joint state"
        )
    if (
        dict(solution.units) != dict(initial.units)
        or any(solution.units[name] != spec.unit for name, spec in specs.items())
        or solution.model_version != initial.model_version
        or solution.calibration_version != initial.calibration_version
    ):
        raise AcceptanceFailure(
            "IK solution changed public units or model/calibration identity"
        )
    if not set(active) <= specs.keys():
        raise AcceptanceFailure(
            "IK adjustable controls must belong to the complete public state"
        )
    if any(
        not math.isfinite(value) or not specs[name].lower <= value <= specs[name].upper
        for name, value in solution.positions.items()
    ):
        raise AcceptanceFailure("IK solution violates finite public joint limits")
    inactive = set(specs) - set(active)
    if any(solution.positions[name] != initial.positions[name] for name in inactive):
        raise AcceptanceFailure("IK solution changed an inactive control")
    return {
        "full_state_joint_count": len(specs),
        "active_controls": sorted(active),
        "locked_controls": sorted(inactive),
        "units": dict(solution.units),
        "model_version": solution.model_version,
        "calibration_version": solution.calibration_version,
    }


def arm_task_frames(description, model):
    arms = {"left_arm", "right_arm"}
    if set(model.tcp_frames) != arms or set(description.groups) != arms | {
        "left_hand",
        "right_hand",
    }:
        raise AcceptanceFailure(
            "Fixed assembly requires both arm TCPs and independent hand joint groups"
        )
    chains = description.kinematic_chains
    if (
        len(chains) != 2
        or {chain.group for chain in chains} != arms
        or any(
            chain.target_frame != model.tcp_frames[chain.group]
            or set(chain.control_joint_names)
            != set(description.groups[chain.group].joint_names)
            or not {"pose", "position"} <= set(chain.constraints)
            for chain in chains
        )
    ):
        raise AcceptanceFailure(
            "Fixed assembly must advertise only the two complete arm IK chains"
        )
    return {group: {frame} for group, frame in model.tcp_frames.items()}


def native_hand_collision_link(model, description, parents, collision_links, group):
    if group not in ("left_hand", "right_hand"):
        raise AcceptanceFailure(
            "Inactive collision body must belong to a hand joint group"
        )
    arm_tcp = model.tcp_frames[group.replace("hand", "arm")]
    for name in description.groups[group].joint_names:
        cursor = model.joints[model.public_joint_map[name]].child
        while cursor != arm_tcp:
            if cursor in collision_links:
                return cursor
            if cursor not in parents:
                break
            cursor = parents[cursor][0]
    raise AcceptanceFailure(
        "Inactive hand has no source collision body below its arm TCP"
    )


def native_fcl_budget(sample_count):
    if type(sample_count) is not int or sample_count <= 0:
        raise AcceptanceFailure(
            "Native FCL budget requires a positive captured frame count"
        )
    # V10 measured 60/5024 ~= .012 s/frame including quadratic persistence.
    # Saved-record profiling removes that overhead; .05 s/frame retains margin
    # for ROS/FCL and larger assemblies without changing command deadlines.
    return {
        "captured_samples": sample_count,
        "startup_allowance_s": 10.0,
        "per_frame_allowance_s": 0.05,
        "wall_budget_s": 10.0 + 0.05 * sample_count,
        "maximum_service_call_s": 5.0,
        "allowed_colliding_samples": 0,
        "policy": "fixed startup plus bounded allowance for every exact captured native frame",
    }


def is_exclusive_ownership_refusal(error):
    return (
        isinstance(error, PermissionError)
        and str(error).partition(";")[0] == "exclusive control is already owned"
    )


def require_control_refusal(contender, *, device_identities=None):
    """Count only the documented ownership refusal, then close our contender."""
    try:
        contender.__enter__()
    except PermissionError as error:
        if device_identities is not None or not is_exclusive_ownership_refusal(error):
            raise
        return {"error": str(error), "type": type(error).__name__}
    except RuntimeError as error:
        if device_identities is None or str(error) not in {
            f"device {identity!r} is already owned" for identity in device_identities
        }:
            raise
        return {"error": str(error), "type": type(error).__name__}
    else:
        raise AcceptanceFailure("A second contender acquired exclusive control")
    finally:
        contender.close()


def acceptance_selection(
    *,
    probe=False,
    daemon_only=False,
    cameras=True,
    inspect=True,
    collision=False,
    detour=False,
    curobo=False,
):
    if (probe and daemon_only) or (daemon_only and (collision or detour or curobo)):
        raise ValueError(
            "Daemon-only diagnostics cannot request probe or collision/planner checks"
        )
    if probe:
        return {
            "scope": "native_measurement_probe",
            "excluded_checks": ["all computation/execution/Inspect cases"],
        }
    excluded = ([] if cameras else ["RGB"]) + (
        [] if inspect else ["Inspect native and daemon"]
    )
    if daemon_only:
        excluded += [
            "authored home and multiple-configuration source FK/hand actuation",
            "computation/submission negatives",
            "forward/moving-reference arm IK",
            "Cartesian tracking and direct cancel/timeout/stop",
            "native pause/step and seeded reset",
            "MoveIt collision/free-path/detour acceptance",
            "cuRobo native collision planning/execution",
            "Inspect native evaluation",
        ]
        return {"scope": "native_daemon_diagnostic", "excluded_checks": excluded}
    excluded += (
        [] if collision else ["MoveIt collision backend acceptance (coordinator gate)"]
    ) + ([] if curobo else ["cuRobo native collision planning/execution (--curobo)"])
    return {
        "scope": "native_robot_acceptance_with_collision"
        if collision or curobo
        else "native_robot_acceptance_without_collision",
        "excluded_checks": excluded,
    }


def legal_action_duration(specs, measured_start, target, requested_s, timeout_s):
    from lia_robots.planning.trajectory import minimum_stop_duration

    durations, limits = {}, {}
    for name, value in target.items():
        spec = specs[name]
        if (
            spec.max_velocity is None
            or spec.max_acceleration is None
            or not math.isfinite(spec.max_velocity)
            or not math.isfinite(spec.max_acceleration)
            or spec.max_velocity <= 0
            or spec.max_acceleration <= 0
        ):
            raise AcceptanceFailure(
                f"Timed acceptance requires declared velocity/acceleration limits: {name}"
            )
        durations[name] = minimum_stop_duration(
            value - measured_start[name], spec.max_velocity, spec.max_acceleration
        )
        limits[name] = {
            "max_velocity": spec.max_velocity,
            "max_acceleration": spec.max_acceleration,
        }
    minimum = max(durations.values())
    selected = max(requested_s, minimum * 1.02)
    if selected >= timeout_s:
        raise AcceptanceFailure(
            "Computed legal action duration exceeds its unchanged wall timeout"
        )
    return {
        "requested_duration_s": requested_s,
        "minimum_duration_s": minimum,
        "minimum_duration_s_by_joint": durations,
        "margin_fraction": 0.02,
        "selected_duration_s": selected,
        "measured_start_positions": measured_start,
        "target_positions": target,
        "declared_joint_limits": limits,
        "timeout_s_unchanged": timeout_s,
        "profile": "rest-to-rest quintic",
    }


def raw_native_robot_state(model, sample):
    """Exact complete native radians for FCL, including measured follower q."""
    from moveit_msgs.msg import RobotState

    names = tuple(model.moving_joints)
    positions = sample["positions"]
    if (
        not names
        or not set(names) <= positions.keys()
        or not all(math.isfinite(positions[name]) for name in names)
    ):
        raise AcceptanceFailure(
            "Raw native FCL requires complete finite moving-joint evidence"
        )
    state = RobotState()
    state.joint_state.name = list(names)
    state.joint_state.position = [positions[name] for name in names]
    state.joint_state.header.frame_id = model.root_frame
    state.joint_state.header.stamp.sec, state.joint_state.header.stamp.nanosec = divmod(
        sample["source_time_ns"], 10**9
    )
    state.is_diff = False
    return state


def wait_native_reset(
    native,
    before,
    moving_joints,
    *,
    wall_start_s=None,
    wall_timeout_s=30.0,
    on_sample=None,
    wall_clock=time.monotonic,
):
    """Prove native restart before freezing, including synchronous reset time.

    A persistent daemon can return cached pre-reset state immediately after the
    reset service responds. Only complete raw feedback in a new source epoch,
    received after the request, proves the native physics publisher restarted.
    """
    moving = set(moving_joints)
    start = wall_clock() if wall_start_s is None else wall_start_s
    if (
        not moving
        or not math.isfinite(start)
        or not math.isfinite(wall_timeout_s)
        or wall_timeout_s <= 0
        or before["source_time_ns"] <= 0
        or before["epoch"] < 0
        or before["sequence"] <= 0
    ):
        raise AcceptanceFailure(
            "Native reset fence requires a complete positive baseline and wall bound"
        )
    if not moving <= before["positions"].keys() or any(
        not math.isfinite(before["positions"][name]) for name in moving
    ):
        raise AcceptanceFailure(
            "Native reset baseline omits finite moving-joint evidence"
        )
    deadline, sequence = start + wall_timeout_s, before["sequence"]
    while True:
        remaining = deadline - wall_clock()
        if remaining <= 0:
            raise AcceptanceFailure(
                "Native reset wall deadline expired before measured readiness"
            )
        try:
            sample = native.latest(after_sequence=sequence, timeout_s=remaining)
        except TimeoutError as error:
            raise AcceptanceFailure(
                "Native reset has no fresh native feedback within its wall deadline"
            ) from error
        if sample["sequence"] <= sequence or sample["epoch"] < before["epoch"]:
            raise AcceptanceFailure(
                "Native reset feedback sequence or source epoch regressed"
            )
        if not moving <= sample["positions"].keys() or any(
            not math.isfinite(sample["positions"][name]) for name in moving
        ):
            raise AcceptanceFailure(
                "Native reset feedback omits finite moving-joint evidence"
            )
        if sample["source_time_ns"] < 0 or sample["received_monotonic_ns"] <= 0:
            raise AcceptanceFailure(
                "Native reset feedback has invalid source or reception time"
            )
        sequence = sample["sequence"]
        elapsed = wall_clock() - start
        ready = (
            sample["epoch"] > before["epoch"]
            and sample["source_time_ns"] > 0
            and sample["received_monotonic_ns"] >= int(start * 1e9)
        )
        if on_sample is not None:
            on_sample(
                {
                    "sequence": sequence,
                    "epoch": sample["epoch"],
                    "source_time_ns": sample["source_time_ns"],
                    "received_monotonic_ns": sample["received_monotonic_ns"],
                    "wall_elapsed_s": elapsed,
                    "required_joint_count": len(moving),
                    "ready": ready,
                }
            )
        if elapsed >= wall_timeout_s:
            raise AcceptanceFailure(
                "Native reset wall deadline expired before measured readiness"
            )
        if ready:
            return sample


def wait_native_partial_motion(
    native,
    before,
    joint_name,
    minimum_rad,
    *,
    is_done,
    is_running,
    minimum_source_s=0.7,
    maximum_source_s=2.0,
    wall_timeout_s=15.0,
    on_sample=None,
    wall_clock=time.monotonic,
):
    """Trigger on measured displacement while an unfinished command is running."""
    if not all(
        math.isfinite(value)
        for value in (minimum_source_s, maximum_source_s, minimum_rad, wall_timeout_s)
    ) or not (
        0 < minimum_source_s < maximum_source_s
        and minimum_rad > 0
        and wall_timeout_s > 0
    ):
        raise AcceptanceFailure(
            "Partial motion requires positive bounded source/wall intervals"
        )
    if joint_name not in before["positions"] or not math.isfinite(
        before["positions"][joint_name]
    ):
        raise AcceptanceFailure(
            "Partial motion requires finite native starting joint evidence"
        )
    wall_start = wall_clock()
    deadline, sample = wall_start + wall_timeout_s, before
    previous_source = before["source_time_ns"]
    while True:
        if is_done():
            raise AcceptanceFailure(
                "Command ended before measured partial native motion"
            )
        remaining = deadline - wall_clock()
        if remaining <= 0:
            raise AcceptanceFailure(
                "Measured partial native motion wall deadline expired"
            )
        try:
            sample = native.latest(
                after_sequence=sample["sequence"], timeout_s=min(2.0, remaining)
            )
        except TimeoutError as error:
            raise AcceptanceFailure(
                "Partial motion has no fresh native feedback within its wall bound"
            ) from error
        if (
            sample["epoch"] != before["epoch"]
            or sample["source_time_ns"] < previous_source
        ):
            raise AcceptanceFailure("Native source epoch changed during partial motion")
        previous_source = sample["source_time_ns"]
        if joint_name not in sample["positions"] or not math.isfinite(
            sample["positions"][joint_name]
        ):
            raise AcceptanceFailure(
                "Partial motion is missing finite native joint feedback"
            )
        elapsed = (sample["source_time_ns"] - before["source_time_ns"]) / 1e9
        delta = sample["positions"][joint_name] - before["positions"][joint_name]
        running = is_running()
        if on_sample is not None:
            on_sample(
                {
                    "sequence": sample["sequence"],
                    "epoch": sample["epoch"],
                    "source_time_ns": sample["source_time_ns"],
                    "source_elapsed_s": elapsed,
                    "wall_elapsed_s": wall_clock() - wall_start,
                    "native_position_rad": sample["positions"][joint_name],
                    "native_delta_rad": delta,
                    "command_running": running,
                }
            )
        if elapsed >= maximum_source_s:
            raise AcceptanceFailure(
                "Measured partial native motion source deadline expired"
            )
        if wall_clock() >= deadline:
            raise AcceptanceFailure(
                "Measured partial native motion wall deadline expired"
            )
        if is_done():
            raise AcceptanceFailure(
                "Command ended before measured partial native motion"
            )
        if elapsed >= minimum_source_s and abs(delta) >= minimum_rad and running:
            return sample


def wait_native_settle(
    native,
    moving_joints,
    relations,
    tolerance,
    *,
    on_samples=None,
    wall_clock=time.monotonic,
):
    """Wait on actual all-joint feedback, preserving transient compliance lag."""
    moving = set(moving_joints)
    if not moving:
        raise AcceptanceFailure(
            "Native settling requires the complete moving-joint inventory"
        )
    first = native.latest()
    source_start, epoch = first["source_time_ns"], first["epoch"]
    wall_start = wall_clock()
    deadline = wall_start + tolerance.settle_wall_timeout_s
    pending, previous_source = [first], source_start
    window_start, window_positions = None, None
    while True:
        remaining = deadline - wall_clock()
        if remaining <= 0:
            raise AcceptanceFailure("Native settling wall deadline expired")
        measurements = []
        for sample in pending:
            stamp = sample["source_time_ns"]
            if sample["epoch"] != epoch or stamp < previous_source:
                raise AcceptanceFailure("Native source epoch changed while settling")
            previous_source = stamp
            names, raw_velocity = sample["name"], sample["velocity"]
            if len(raw_velocity) != len(names):
                raise AcceptanceFailure(
                    "Native settling requires all moving-joint velocities"
                )
            velocities = dict(zip(names, raw_velocity, strict=True))
            positions = sample["positions"]
            if not moving <= positions.keys() or not moving <= velocities.keys():
                raise AcceptanceFailure(
                    "Native settling is missing moving-joint positions/velocities"
                )
            errors = {
                name: abs(
                    positions[name]
                    - (
                        positions[relation["joint"]] * relation.get("multiplier", 1)
                        + relation.get("offset", 0)
                    )
                )
                for name, relation in relations.items()
            }
            qualified = all(
                abs(velocities[name]) <= tolerance.settle_velocity_rad_s
                for name in moving
            )
            qualified = qualified and all(
                value <= tolerance.mimic_rad for value in errors.values()
            )
            drift = {}
            if qualified:
                if window_start is None:
                    window_start, window_positions = (
                        stamp,
                        {name: positions[name] for name in moving},
                    )
                drift = {
                    name: abs(positions[name] - window_positions[name])
                    for name in moving
                }
                qualified = all(
                    value <= tolerance.fk_rotation_rad for value in drift.values()
                )
            if not qualified:
                window_start, window_positions = None, None
            measurements.append(
                {
                    "sequence": sample["sequence"],
                    "epoch": epoch,
                    "source_time_ns": stamp,
                    "positions_rad": {name: positions[name] for name in moving},
                    "velocities_rad_s": {name: velocities[name] for name in moving},
                    "mimic_errors_rad": errors,
                    "window_drift_rad": drift,
                    "qualified": qualified,
                }
            )
        if on_samples is not None:
            on_samples(measurements)
        if wall_clock() >= deadline:
            raise AcceptanceFailure("Native settling wall deadline expired")
        elapsed = (stamp - source_start) / 1e9
        if elapsed > tolerance.settle_source_timeout_s:
            raise AcceptanceFailure("Native settling source-time deadline expired")
        stable = 0.0 if window_start is None else (stamp - window_start) / 1e9
        if window_start is not None and stable >= tolerance.settle_hold_s:
            return {
                "joint_sequence": sample["sequence"],
                "source_time_ns": stamp,
                "epoch": epoch,
                "source_elapsed_s": elapsed,
                "stable_source_s": stable,
                "velocity_tolerance_rad_s": tolerance.settle_velocity_rad_s,
                "joint_drift_tolerance_rad": tolerance.fk_rotation_rad,
                "mimic_tolerance_rad": tolerance.mimic_rad,
                "source_timeout_s": tolerance.settle_source_timeout_s,
                "wall_timeout_s": tolerance.settle_wall_timeout_s,
            }
        remaining = deadline - wall_clock()
        if remaining <= 0:
            raise AcceptanceFailure("Native settling wall deadline expired")
        try:
            native.latest(after_sequence=sample["sequence"], timeout_s=remaining)
        except TimeoutError as error:
            raise AcceptanceFailure(
                "Native settling wall deadline without fresh feedback"
            ) from error
        pending = native.since(sample["sequence"])
        if not pending:
            raise AcceptanceFailure(
                "Native settling fresh sample was missing from retained raw evidence"
            )


class NativeFeedback:
    """Bounded in-memory raw samples, with a lossless on-disk joint sample log."""

    def __init__(self, path, *, capacity=20000, topic="/joint_states"):
        self.path, self.topic = Path(path), topic
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a", encoding="utf-8", newline="\n")
        self.journal_start = self.journal_end = self.file.tell()
        self.journal_digest = hashlib.sha256()
        self.journal_recoveries = []
        self.invalid_path = self.path.with_name(self.path.stem + "-invalid.jsonl")
        self.invalid_file = self.invalid_path.open("a")
        self.condition = threading.Condition()
        self.samples = deque(maxlen=capacity)
        self.epoch = 0
        self.count = 0
        self.error = None
        self.clock_time_ns = None
        self.context = self.node = self.executor = self.thread = None

    def __enter__(self):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from rosgraph_msgs.msg import Clock

        self.context = Context()
        try:
            rclpy.init(args=[], context=self.context)
            self.node = Node(
                "lia_robot_acceptance_" + str(os.getpid()), context=self.context
            )
            self.node.create_subscription(
                JointState, self.topic, self.receive, qos_profile_sensor_data
            )
            self.node.create_subscription(
                Clock, "/clock", self.receive_clock, qos_profile_sensor_data
            )
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            self.thread = threading.Thread(target=self.executor.spin, daemon=True)
            self.thread.start()
            self.latest()
            return self
        except BaseException:
            self.close()
            raise

    def receive_clock(self, message):
        with self.condition:
            self.clock_time_ns = message.clock.sec * 10**9 + message.clock.nanosec
            self.condition.notify_all()

    def receive(self, message):
        with self.condition:
            try:
                names, positions = list(message.name), list(message.position)
                if (
                    len(names) != len(positions)
                    or len(set(names)) != len(names)
                    or not names
                    or not all(math.isfinite(value) for value in positions)
                ):
                    raise AcceptanceFailure("Malformed native feedback names/positions")
                for field in ("velocity", "effort"):
                    values = list(getattr(message, field, ()))
                    if values and (
                        len(values) != len(names)
                        or not all(math.isfinite(v) for v in values)
                    ):
                        raise AcceptanceFailure(f"Malformed native feedback {field}")
                stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
                if self.samples and stamp < self.samples[-1]["source_time_ns"]:
                    self.epoch += 1
                self.count += 1
                record = {
                    "sequence": self.count,
                    "epoch": self.epoch,
                    "source_time_ns": stamp,
                    "received_monotonic_ns": time.monotonic_ns(),
                    "name": names,
                    "position": positions,
                    "velocity": list(getattr(message, "velocity", ())),
                    "effort": list(getattr(message, "effort", ())),
                    "clock_time_ns_at_receive": self.clock_time_ns,
                    "header_frame_id": getattr(message.header, "frame_id", ""),
                    "positions": dict(zip(names, positions, strict=True)),
                }
                encoded = json.dumps(record, allow_nan=False) + "\n"
                self.file.write(encoded)
                self.file.flush()
                self.journal_digest.update(encoded.encode("utf-8"))
                self.journal_end = self.file.tell()
                self.samples.append(record)
            except BaseException as error:
                # Strict JSON cannot carry NaN/Inf. Preserve every original
                # received IEEE float bit pattern before reporting the failure.
                rejected = {
                    "source_time_ns": _stamp(message.header),
                    "received_monotonic_ns": time.monotonic_ns(),
                    "clock_time_ns_at_receive": self.clock_time_ns,
                    "valid_samples_before": self.count,
                    "header_frame_id": getattr(message.header, "frame_id", ""),
                    "name": list(message.name),
                    "error": str(error),
                }
                rejected.update(
                    {
                        field + "_float64_le_hex": [
                            struct.pack("<d", value).hex()
                            for value in getattr(message, field, ())
                        ]
                        for field in ("position", "velocity", "effort")
                    }
                )
                self.invalid_file.write(json.dumps(rejected, allow_nan=False) + "\n")
                self.invalid_file.flush()
                if self.error is None:
                    self.error = AcceptanceFailure(f"Invalid native feedback: {error}")
            self.condition.notify_all()

    def latest(self, *, after_sequence=None, timeout_s=30):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.error is not None
                or self.samples
                and (
                    after_sequence is None
                    or self.samples[-1]["sequence"] > after_sequence
                ),
                timeout=timeout_s,
            )
            if self.error is not None:
                raise self.error
            if not ready:
                raise TimeoutError("Missing fresh native /joint_states feedback")
            return self.samples[-1]

    def since(self, sequence):
        with self.condition:
            if self.error is not None:
                raise self.error
            if type(sequence) is not int or not 0 <= sequence <= self.count:
                raise AcceptanceFailure(
                    "Native tracking cursor is invalid or beyond received feedback"
                )
            samples = [
                record for record in self.samples if record["sequence"] > sequence
            ]
            if (
                sequence == self.count
                or samples
                and samples[0]["sequence"] == sequence + 1
            ):
                return samples
            # Pin the flushed journal span before releasing the callback lock.
            # The writer can append new frames during recovery; this read owns
            # exactly the already-received prefix and never blocks their arrival.
            end, count, expected_hash = (
                self.journal_end,
                self.count,
                self.journal_digest.hexdigest(),
            )
            retained = tuple(self.samples)
        return self.recover_journal(sequence, end, count, expected_hash, retained)

    def recover_journal(self, sequence, end, count, expected_hash, retained):
        records, previous, digest = [], None, hashlib.sha256()
        remaining = end - self.journal_start
        try:
            with self.path.open("rb") as journal:
                journal.seek(self.journal_start)
                while remaining:
                    line = journal.readline(remaining)
                    if not line or not line.endswith(b"\n"):
                        raise AcceptanceFailure(
                            "Native joint journal is truncated or has a missing record"
                        )
                    remaining -= len(line)
                    digest.update(line)
                    record = json.loads(line)
                    names, values = record["name"], record["position"]
                    integers = (
                        "sequence",
                        "epoch",
                        "source_time_ns",
                        "received_monotonic_ns",
                    )
                    if (
                        any(
                            type(record[key]) is not int or record[key] < 0
                            for key in integers
                        )
                        or not isinstance(names, list)
                        or not names
                        or any(not isinstance(name, str) for name in names)
                        or len(set(names)) != len(names)
                        or not isinstance(values, list)
                        or len(values) != len(names)
                        or record["positions"] != dict(zip(names, values, strict=True))
                        or not isinstance(record["header_frame_id"], str)
                    ):
                        raise AcceptanceFailure(
                            "Native joint journal has a malformed record"
                        )
                    for field in ("position", "velocity", "effort"):
                        values = record[field]
                        if (
                            not isinstance(values, list)
                            or values
                            and len(values) != len(names)
                            or any(
                                type(value) not in (int, float)
                                or not math.isfinite(value)
                                for value in values
                            )
                        ):
                            raise AcceptanceFailure(
                                "Native joint journal has malformed/nonfinite joint values"
                            )
                    clock = record["clock_time_ns_at_receive"]
                    if clock is not None and (type(clock) is not int or clock < 0):
                        raise AcceptanceFailure(
                            "Native joint journal has a malformed playback clock"
                        )
                    expected_sequence = (
                        1 if previous is None else previous["sequence"] + 1
                    )
                    expected_epoch = (
                        0
                        if previous is None
                        else previous["epoch"]
                        + (record["source_time_ns"] < previous["source_time_ns"])
                    )
                    if (
                        record["sequence"] != expected_sequence
                        or record["sequence"] > count
                        or record["epoch"] != expected_epoch
                        or previous is not None
                        and record["received_monotonic_ns"]
                        < previous["received_monotonic_ns"]
                    ):
                        raise AcceptanceFailure(
                            "Native joint journal has a sequence, epoch or reception-time gap"
                        )
                    previous = record
                    if record["sequence"] > sequence:
                        records.append(record)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise AcceptanceFailure(
                f"Native joint journal could not be recovered: {error}"
            ) from error
        if (
            previous is None
            or previous["sequence"] != count
            or len(records) != count - sequence
            or digest.hexdigest() != expected_hash
            or retained
            and records[-len(retained) :] != list(retained)
        ):
            raise AcceptanceFailure(
                "Native joint journal is incomplete or differs from the captured SHA256/state"
            )
        with self.condition:
            if self.error is not None:
                raise self.error
            self.journal_recoveries.append(
                {
                    "after_sequence": sequence,
                    "through_sequence": count,
                    "returned_samples": len(records),
                    "session_start_byte": self.journal_start,
                    "through_byte": end,
                    "captured_prefix_sha256": expected_hash,
                    "sequence_epoch_state_integrity_verified": True,
                }
            )
        return records

    def journal_evidence(self):
        with self.condition:
            return {
                "path": str(self.path.resolve()),
                "cache_capacity": self.samples.maxlen,
                "session_start_byte": self.journal_start,
                "through_byte": self.journal_end,
                "through_sequence": self.samples[-1]["sequence"] if self.samples else 0,
                "captured_prefix_sha256": self.journal_digest.hexdigest(),
                "raw_joint_values_and_timestamps_modified": False,
                "recoveries": list(self.journal_recoveries),
            }

    def quiescent(self, *, quiet_s=0.15, timeout_s=5):
        """Drain in-flight DDS feedback after the simulator is paused."""
        deadline = time.monotonic() + timeout_s
        with self.condition:
            sequence = self.count
            quiet_until = time.monotonic() + quiet_s
            while time.monotonic() < deadline:
                self.condition.wait(
                    timeout=max(0, min(quiet_until, deadline) - time.monotonic())
                )
                if self.error:
                    raise self.error
                if self.count != sequence:
                    sequence = self.count
                    quiet_until = time.monotonic() + quiet_s
                elif time.monotonic() >= quiet_until:
                    return self.latest()
        raise AcceptanceFailure(
            "Native joint feedback kept advancing while simulation was paused"
        )

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(timeout_sec=2)
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.node is not None:
            self.node.destroy_node()
        if self.context is not None and self.context.ok():
            self.context.shutdown()
        if not self.file.closed:
            self.file.close()
        if not self.invalid_file.closed:
            self.invalid_file.close()
        self.executor = self.node = self.context = self.thread = None

    def __exit__(self, *args):
        self.close()


def _entity_pose(state):
    pose = state.pose
    return {
        "translation_m": [pose.position.x, pose.position.y, pose.position.z],
        "quaternion_xyzw": [
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ],
    }


def _stamp(header):
    return header.stamp.sec * 10**9 + header.stamp.nanosec


class FrozenOracle:
    """Actual world body poses with measured immutable source-frame corrections."""

    def __init__(self, control, native, frame_evidence, source_urdf, output):
        self.control, self.native = control, native
        self.frames, self.source_urdf = frame_evidence, Path(source_urdf)
        self.output = Path(output)
        self.counter = 0
        _, self.links, self.parents, self.root = _urdf(source_urdf)
        if set(self.frames["links"]) != set(self.links):
            raise AcceptanceFailure(
                "Native frame evidence must cover every source URDF link exactly"
            )
        if (
            self.frames["source_urdf_sha256"]
            != hashlib.sha256(self.source_urdf.read_bytes()).hexdigest()
        ):
            raise AcceptanceFailure(
                "Native frame evidence belongs to a different simulator source URDF"
            )
        for name, entry in self.frames["links"].items():
            _rigid(entry["native_from_source"])
            if not entry["native_prim"].startswith(self.frames["robot_prim"] + "/"):
                raise AcceptanceFailure(
                    f"Native source link outside requested robot: {name}"
                )

    def snapshot(self, name, *, resume=True):
        from simulation_interfaces.msg import SimulationState

        self.control.set_state(SimulationState.STATE_PAUSED)
        try:
            previous = self.native.latest()
            self.control.step(4)
            self.native.latest(after_sequence=previous["sequence"], timeout_s=10)
            joints = self.native.quiescent()
            clock_ns = self.native.clock_time_ns
            bodies, times, source_poses = {}, {}, {}
            for entry in self.frames["links"].values():
                path = entry["native_prim"]
                if path in bodies:
                    continue
                state = self.control.entity_state(path)
                stamp = _stamp(state.header)
                bodies[path] = {
                    "pose": _entity_pose(state),
                    "reported_source_time_ns": stamp,
                    "frame_id": state.header.frame_id,
                    "received_monotonic_ns": time.monotonic_ns(),
                }
                # Native sim_control leaves EntityState.header at zero in 6.1.
                # Do not substitute the ahead-of-physics playback /clock here.
                # Attribute it to raw native physics feedback only after proving
                # every independent joint matches the frozen relative body pose.
                if stamp == 0 and clock_ns is None:
                    raise AcceptanceFailure(
                        "EntityState has no timestamp and frozen /clock was not observed"
                    )
                times[path] = stamp or joints["source_time_ns"]
            validate_frozen_times(joints["source_time_ns"], times)
            if self.native.latest()["sequence"] != joints["sequence"]:
                raise AcceptanceFailure(
                    "Native feedback advanced during a frozen pose snapshot"
                )
            for link, entry in self.frames["links"].items():
                source_poses[link] = pose_dict(
                    pose_matrix(bodies[entry["native_prim"]]["pose"])
                    @ np.array(entry["native_from_source"])
                )
            self.counter += 1
            result = {
                "name": name,
                "source_time_ns": joints["source_time_ns"],
                "epoch": joints["epoch"],
                "native_joint_sample": joints,
                "native_bodies": bodies,
                "world_from_source_links": source_poses,
                "root_frame": self.root,
                "world_from_root": source_poses[self.root],
                "physics_frozen": True,
            }
            _, body_angles = self.native_angles(result)
            independent = {
                joint.get("name")
                for _, joint in self.parents.values()
                if joint.get("type") != "fixed" and joint.find("mimic") is None
            }
            if not independent <= joints["positions"].keys():
                raise AcceptanceFailure(
                    "Frozen raw native feedback omits an independent source joint"
                )
            measured = {
                name: value
                for name, value in joints["positions"].items()
                if name in body_angles
            }
            alignment = validate_frozen_joint_alignment(
                measured, body_angles, Tolerances().native_limit_rad
            )
            result["time_alignment"] = {
                "raw_joint_physics_source_time_ns": joints["source_time_ns"],
                "playback_clock_ns": clock_ns,
                "playback_clock_lead_ns": None
                if clock_ns is None
                else clock_ns - joints["source_time_ns"],
                "native_joint_to_frozen_body_errors_rad": alignment,
                "native_float_tolerance_rad": Tolerances().native_limit_rad,
                "pose_time_attribution": "zero-stamped EntityState attributed to raw native physics sample "
                "after all measured joint/body rotations agree within float precision",
                "raw_joint_values_and_timestamps_modified": False,
                "pose_coordinates": "world USD/PhysX; native header frame_id names the entity",
            }
            path = self.output / "snapshots" / f"{self.counter:03d}-{name}.json"
            _write(path, result)
            result["artifact"] = str(path.resolve())
            return result
        finally:
            if resume:
                self.control.set_state(SimulationState.STATE_PLAYING)

    def relative_pose(self, snapshot, frame, reference=None):
        reference = reference or self.root
        poses = snapshot["world_from_source_links"]
        if frame not in poses or reference not in poses:
            raise AcceptanceFailure(
                f"Native frame/reference missing: {frame}/{reference}"
            )
        return pose_dict(
            np.linalg.inv(pose_matrix(poses[reference])) @ pose_matrix(poses[frame])
        )

    def native_angles(self, snapshot):
        """Measure every movable source angle from native source-link transforms."""
        from scipy.spatial.transform import Rotation

        measured = dict(snapshot["native_joint_sample"]["positions"])
        pose_angles = {}
        poses = snapshot["world_from_source_links"]
        for child, (parent, joint) in self.parents.items():
            if joint.get("type") not in ("revolute", "continuous"):
                continue
            relative = np.linalg.inv(_origin(joint.find("origin"))) @ (
                np.linalg.inv(pose_matrix(poses[parent])) @ pose_matrix(poses[child])
            )
            axis_node = joint.find("axis")
            axis = np.array(
                [
                    float(v)
                    for v in (
                        axis_node.get("xyz", "1 0 0")
                        if axis_node is not None
                        else "1 0 0"
                    ).split()
                ]
            )
            axis /= np.linalg.norm(axis)
            angle = float(
                np.dot(Rotation.from_matrix(relative[:3, :3]).as_rotvec(), axis)
            )
            pose_angles[joint.get("name")] = angle
            # Native broadcaster commonly exports independent joints only.
            # Missing mimics are still measured, using the actual two body poses.
            if joint.find("mimic") is not None and joint.get("name") not in measured:
                measured[joint.get("name")] = angle
        return measured, pose_angles


def _versions():
    names = (
        "lia-robots",
        "lia-sim",
        "numpy",
        "scipy",
        "inspect-robots",
        "rclpy",
        "pyzmq",
    )
    result = {}
    for name in names:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def acceptance_manifest(config_file, sim_output, description, frames):
    import lia_sim
    import lia_robots

    runtime_path = Path(sim_output) / "runtime.json"
    if not runtime_path.is_file():
        raise AcceptanceFailure(
            f"Missing exact simulator runtime versions/config: {runtime_path}"
        )
    runtime = json.loads(runtime_path.read_text())
    if runtime.get("ros_domain_id") != os.environ.get("ROS_DOMAIN_ID", "0"):
        raise AcceptanceFailure("Harness and simulator ROS domains differ")
    instances = [
        item for item in runtime["robots"] if item["robot_id"] == description.robot_id
    ]
    if len(instances) != 1 or instances[0]["robot_type"] != description.robot_type:
        raise AcceptanceFailure(
            "Simulator runtime belongs to a different robot type/instance"
        )
    native_folder = Path(sim_output) / "robots" / description.robot_id
    physics_path, authored_path = (
        native_folder / "scene.json",
        native_folder / "scene.usda",
    )
    if not physics_path.is_file() or not authored_path.is_file():
        raise AcceptanceFailure(
            f"Missing exact authored native physics evidence: {native_folder}"
        )
    native_physics = json.loads(physics_path.read_text())
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
    )
    source_hashes = {}
    for package in (lia_sim, lia_robots):
        directory = Path(package.__file__).resolve().parent
        source_hashes.update(
            {str(path): _sha(path) for path in directory.rglob("*.py")}
        )
    return {
        "argv": sys.argv,
        "robot_type": description.robot_type,
        "robot_id": description.robot_id,
        "description": _json(description),
        "model_version": description.model_ref.version,
        "calibration_version": description.calibration_version,
        "robot_config": str(Path(config_file).resolve()),
        "robot_config_sha256": _sha(config_file),
        "simulator_runtime": runtime,
        "runtime_sha256": _sha(runtime_path),
        "native_physics": native_physics,
        "native_physics_sha256": _sha(physics_path),
        "native_authored_usd_sha256": _sha(authored_path),
        "native_frame_evidence": frames,
        "packages": _versions(),
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": git.stdout.strip(),
        "git_status": dirty.stdout.splitlines(),
        "module_files": {
            "lia_sim": lia_sim.__file__,
            "lia_robots": lia_robots.__file__,
        },
        "python_source_sha256": source_hashes,
        "harness_source_sha256_at_import": _HARNESS_SOURCE_SHA256,
        "environment": {
            key: os.environ.get(key)
            for key in (
                "ROS_DOMAIN_ID",
                "ROS_LOCALHOST_ONLY",
                "ROS_DISTRO",
                "RMW_IMPLEMENTATION",
            )
        },
        "oracle": "/joint_states native ros2_control + GetEntityState USD/PhysX body world poses",
        "frame_direction": "T_world_source = T_world_native @ T_native_source; "
        "T_reference_source = inverse(T_world_reference) @ T_world_source",
    }


def validate_model_correspondence(source_urdf, model):
    """Prove the packaged computation model matches the independently imported source."""
    source, links, _, root = _urdf(source_urdf)
    if root != model.root_frame or set(links) != set(model.frames):
        raise AcceptanceFailure(
            "Packaged computation model and native source frame inventory differ"
        )
    source_joints = {joint.get("name"): joint for joint in source.findall("joint")}
    if set(source_joints) != set(model.joints):
        raise AcceptanceFailure(
            "Packaged computation model and native source joints differ"
        )
    for name, native in source_joints.items():
        packaged = model.joints[name]
        if (
            native.get("type") != packaged.kind
            or native.find("parent").get("link") != packaged.parent
            or native.find("child").get("link") != packaged.child
        ):
            raise AcceptanceFailure(
                f"Packaged/native model joint topology differs: {name}"
            )
        origin = native.find("origin")
        translation = (
            tuple(float(v) for v in origin.get("xyz", "0 0 0").split())
            if origin is not None
            else (0.0,) * 3
        )
        rotation = (
            tuple(float(v) for v in origin.get("rpy", "0 0 0").split())
            if origin is not None
            else (0.0,) * 3
        )
        axis_node = native.find("axis")
        axis = (
            tuple(float(v) for v in axis_node.get("xyz", "1 0 0").split())
            if axis_node is not None
            else (1.0, 0.0, 0.0)
        )
        if (
            translation != packaged.translation_m
            or rotation != packaged.rpy_rad
            or (
                packaged.kind != "fixed"
                and not np.allclose(axis, packaged.axis, atol=1e-12)
            )
        ):
            raise AcceptanceFailure(
                f"Packaged/native model source frame differs: {name}"
            )
        if native.get("type") in ("revolute", "prismatic"):
            limit = native.find("limit")
            if (
                float(limit.get("lower")) != packaged.lower
                or float(limit.get("upper")) != packaged.upper
            ):
                raise AcceptanceFailure(f"Packaged/native model limits differ: {name}")
        mimic = native.find("mimic")
        if (
            (mimic is None) != (packaged.mimic is None)
            or mimic is not None
            and (
                mimic.get("joint") != packaged.mimic.joint
                or float(mimic.get("multiplier", 1)) != packaged.mimic.multiplier
                or float(mimic.get("offset", 0)) != packaged.mimic.offset
            )
        ):
            raise AcceptanceFailure(
                f"Packaged/native model mimic relation differs: {name}"
            )


def public_state_from_native(description, protocol, native_positions, *, rounded=False):
    """Convert raw native rad independently of the rounded device-state message."""
    result, quanta = {}, {}
    for group, spec in description.groups.items():
        native_names = (protocol.arm_names | protocol.hand_names)[group]
        if len(spec.joint_names) != len(native_names):
            raise AcceptanceFailure(f"Native/public joint cardinality differs: {group}")
        if spec.unit == "count":
            codec = protocol.hand_protocols[group]
            if not hasattr(codec, "angles"):
                raise AcceptanceFailure(
                    f"Count device lacks declared native conversion: {group}"
                )
            low, high = codec.angles([0.0] * 20), codec.angles([255.0] * 20)
            for public, native, zero, maximum in zip(
                spec.joint_names, native_names, low, high, strict=True
            ):
                if native not in native_positions:
                    raise AcceptanceFailure(f"Missing native joint: {native}")
                count = (native_positions[native] - zero) * 255 / (maximum - zero)
                result[public] = float(round(count)) if rounded else float(count)
                quanta[native] = abs(maximum - zero) / 510  # half an integer count
        elif spec.unit == "rad":
            for public, native in zip(spec.joint_names, native_names, strict=True):
                if native not in native_positions:
                    raise AcceptanceFailure(f"Missing native joint: {native}")
                result[public] = native_positions[native]
        else:
            raise AcceptanceFailure(
                f"Unsupported native assembly unit: {group}/{spec.unit}"
            )
    if set(result) != {joint.name for joint in description.joints}:
        raise AcceptanceFailure(
            "Public groups did not cover the complete measured body state"
        )
    return result, quanta


def quantization_bounds(source_urdf, frame, half_steps):
    """Conservative frame displacement from declared codec step sizes and URDF lengths."""
    _, _, parents, _ = _urdf(source_urdf)
    chain, cursor = [], frame
    while cursor in parents:
        parent, joint = parents[cursor]
        chain.append(joint)
        cursor = parent
    translation, rotation, distal_length = 0.0, 0.0, 0.0
    for joint in chain:
        mimic = joint.find("mimic")
        step = half_steps.get(joint.get("name"), 0.0)
        if mimic is not None and joint.get("name") not in half_steps:
            step = abs(float(mimic.get("multiplier", 1))) * half_steps.get(
                mimic.get("joint"), 0.0
            )
        translation += distal_length * step
        rotation += step
        distal_length += float(np.linalg.norm(_origin(joint.find("origin"))[:3, 3]))
    return translation, rotation


def tracking_errors(trajectory, samples, source_start_ns):
    """Raw native tracking along named trajectory points, measured in source time."""
    from lia_robots.planning.trajectory import evaluate_segment, normalize, start_point

    trajectory = normalize(trajectory)
    points = (start_point(trajectory), *trajectory.points)
    times = np.array([point.time_from_start_s for point in points])
    if not samples:
        raise AcceptanceFailure("Trajectory has no native feedback samples")
    records = []
    for sample in samples:
        t = (sample["source_time_ns"] - source_start_ns) / 1e9
        if t < times[0] or t > times[-1]:
            continue
        segment = min(
            len(points) - 2, max(0, int(np.searchsorted(times, t, side="right")) - 1)
        )
        values = evaluate_segment(points[segment], points[segment + 1], t)
        expected = dict(zip(trajectory.joint_names, values, strict=True))
        missing = set(expected) - sample["positions"].keys()
        if missing:
            raise AcceptanceFailure(
                f"Tracking feedback missing joints: {sorted(missing)}"
            )
        errors = {
            name: abs(sample["positions"][name] - value)
            for name, value in expected.items()
        }
        records.append(
            {
                "sequence": sample["sequence"],
                "source_time_ns": sample["source_time_ns"],
                "trajectory_time_s": t,
                "expected_rad": expected,
                "errors_rad": errors,
            }
        )
    if len(records) < 3:
        raise AcceptanceFailure(
            "Trajectory tracking needs at least three native samples within its duration"
        )
    return records


class AcceptanceRun:
    def __init__(self, robot, protocol, oracle, evidence, tolerances):
        from lia_robots.models import load_model

        self.robot, self.protocol, self.oracle, self.evidence, self.tolerance = (
            robot,
            protocol,
            oracle,
            evidence,
            tolerances,
        )
        self.description = robot.describe()
        self.model = load_model(self.description.model_ref)
        validate_model_correspondence(self.oracle.source_urdf, self.model)
        self.evidence.report["manifest"]["packaged_model_urdf"] = str(
            self.model.urdf_path
        )
        self.evidence.report["manifest"]["packaged_model_urdf_sha256"] = _sha(
            self.model.urdf_path
        )
        self.evidence.report["manifest"]["model_limitations"] = list(
            self.model.limitations
        )
        self.evidence.flush()
        self.required_frames = arm_task_frames(self.description, self.model)
        self.seen = {group: set() for group in self.required_frames}
        self.snapshots = []
        self.required = []
        self._verifier = None

    @contextmanager
    def case(self, name):
        self.required.append(name)
        print(f"ACCEPTANCE {name}", flush=True)
        with self.evidence.case(name):
            yield

    def configuration(self, snapshot, *, rounded=False):
        raw, _ = self.oracle.native_angles(snapshot)
        return self.configuration_from_positions(raw, rounded=rounded)

    def configuration_from_positions(self, raw, *, rounded=False):
        from lia_robots.models.computation import JointConfiguration

        state, half_steps = public_state_from_native(
            self.description, self.protocol, raw, rounded=rounded
        )
        adjusted = {}
        for joint in self.description.joints:
            value = state[joint.name]
            if joint.lower <= value <= joint.upper:
                continue
            limit_tolerance = self.tolerance.native_limit_rad
            if joint.unit == "count":
                native_name = self.model.public_joint_map[joint.name]
                limit_tolerance /= 2 * half_steps[native_name]
            bounded = min(joint.upper, max(joint.lower, value))
            if abs(bounded - value) > limit_tolerance:
                raise AcceptanceFailure(
                    f"Native measured state exceeds a model hard limit: {joint.name}/{value}"
                )
            state[joint.name] = bounded
            adjusted[joint.name] = {
                "measured_public_value": value,
                "limit_value": bounded,
                "measurement_tolerance_in_public_unit": limit_tolerance,
            }
        if adjusted:
            self.evidence.record(
                "public_state_float_limit_projection",
                {
                    "joints": adjusted,
                    "scope": "typed public computation only; raw diagnostic and native evidence remain unmodified",
                },
            )
        return JointConfiguration(
            state,
            {joint.name: joint.unit for joint in self.description.joints},
            self.description.model_ref.version,
            self.description.calibration_version,
        )

    def mimic_relations(self):
        result = {}
        for _, joint in self.oracle.parents.values():
            mimic = joint.find("mimic")
            if mimic is not None:
                result[joint.get("name")] = {
                    "joint": mimic.get("joint"),
                    "multiplier": float(mimic.get("multiplier", 1)),
                    "offset": float(mimic.get("offset", 0)),
                }
        return result

    def check_home(self, snapshot):
        physics = self.evidence.report["manifest"]["native_physics"]
        expected = {
            item["name"]: item["initial"] for item in physics["config"]["joints"]
        }
        if set(expected) != set(self.model.independent_joints):
            raise AcceptanceFailure(
                "Authored native initial conditions omit an independent source joint"
            )
        measured = snapshot["native_joint_sample"]["positions"]
        self.evidence.record(
            "native_home_initial_conditions",
            {
                "expected_rad": expected,
                "measured_rad": {name: measured[name] for name in expected},
                "source": "exact simulator scene.json config.joints initial values",
                "source_time_ns": snapshot["source_time_ns"],
                "epoch": snapshot["epoch"],
                "tolerance_rad": self.tolerance.native_joint_rad,
            },
        )
        self.evidence.record(
            "native_home_errors_rad",
            check_native_home(measured, expected, self.tolerance.native_joint_rad),
        )

    def record_native_motion(self, before, command_id):
        samples = self.oracle.native.since(before["sequence"])
        relations = self.mimic_relations()
        measured = []
        for sample in samples:
            positions = sample["positions"]
            measured.append(
                {
                    "sequence": sample["sequence"],
                    "epoch": sample["epoch"],
                    "source_time_ns": sample["source_time_ns"],
                    "velocities_rad_s": dict(
                        zip(sample["name"], sample["velocity"], strict=True)
                    ),
                    "mimic_errors_rad": {
                        name: abs(
                            positions[name]
                            - (
                                positions[relation["joint"]] * relation["multiplier"]
                                + relation["offset"]
                            )
                        )
                        for name, relation in relations.items()
                    },
                }
            )
        path = self.evidence.output / "motion" / (command_id + ".json")
        _write(
            path,
            {
                "before_native_sample": before,
                "command_id": command_id,
                "samples": measured,
                "raw_positions_artifact": str(self.oracle.native.path.resolve()),
                "invalid_feedback_artifact": str(
                    self.oracle.native.invalid_path.resolve()
                ),
                "scope": "dynamic native compliance and velocity measurements; static FK settling is separate",
            },
        )
        self.evidence.record(
            "dynamic_native_motion",
            {
                "artifact": path.resolve(),
                "sha256": _sha(path),
                "command_id": command_id,
                "samples": len(measured),
                "first_sequence": samples[0]["sequence"]
                if samples
                else before["sequence"],
                "last_sequence": samples[-1]["sequence"]
                if samples
                else before["sequence"],
                "peak_mimic_errors_rad": {
                    name: max(
                        (item["mimic_errors_rad"][name] for item in measured),
                        default=0.0,
                    )
                    for name in relations
                },
                "peak_velocity_rad_s": max(
                    (
                        abs(value)
                        for item in measured
                        for value in item["velocities_rad_s"].values()
                    ),
                    default=0.0,
                ),
                "invalid_native_feedback": self.oracle.native.error is not None,
                "static_mimic_gate_rad_unchanged": self.tolerance.mimic_rad,
            },
        )

    def snapshot(self, name, *, settled=True):
        if settled:
            result = wait_native_settle(
                self.oracle.native,
                self.model.moving_joints,
                self.mimic_relations(),
                self.tolerance,
                on_samples=lambda samples: self.evidence.record(
                    "native_settling_samples",
                    {
                        "snapshot": name,
                        "samples": samples,
                        "raw_artifact": self.oracle.native.path.resolve(),
                    },
                ),
            )
            self.evidence.record("native_settled", {"snapshot": name, **result})
        result = self.oracle.snapshot(name)
        if settled:
            sample = result["native_joint_sample"]
            velocities = dict(zip(sample["name"], sample["velocity"], strict=True))
            actual_velocity = {
                joint: velocities[joint] for joint in self.model.moving_joints
            }
            self.evidence.record(
                "static_snapshot_velocities_rad_s",
                {
                    "snapshot": name,
                    "velocities": actual_velocity,
                    "tolerance_rad_s": self.tolerance.settle_velocity_rad_s,
                },
            )
            if any(
                abs(value) > self.tolerance.settle_velocity_rad_s
                for value in actual_velocity.values()
            ):
                raise AcceptanceFailure(
                    "Native frozen static snapshot moved beyond settling velocity bound"
                )
            check_mimics(
                self.mimic_relations(), sample["positions"], self.tolerance.mimic_rad
            )
        self.evidence.record(
            "native_snapshot",
            {
                "artifact": result["artifact"],
                "source_time_ns": result["source_time_ns"],
                "epoch": result["epoch"],
                "native_joint_sequence": result["native_joint_sample"]["sequence"],
            },
        )
        return result

    def submit_positions(self, group, positions, *, duration_s=1.5, timeout_s=30):
        from lia_robots.core.types import CommandStatus, RobotAction

        spec = self.description.groups[group]
        target = {name: positions[name] for name in spec.joint_names}
        joints = {joint.name: joint for joint in self.description.joints}
        for name, value in target.items():
            # A raw measured state can have a tiny endpoint residual. Command
            # targets use declared limits and count quantization, with original
            # measured state retained as a separate record.
            bounded = min(joints[name].upper, max(joints[name].lower, value))
            if abs(value - bounded) > (
                1.0 if spec.unit == "count" else self.tolerance.native_limit_rad
            ):
                raise AcceptanceFailure(
                    f"Calculated command exceeds declared execution limits: {name}/{value}"
                )
            target[name] = bounded
            if spec.integer_positions:
                target[name] = round(target[name])
        before = self.oracle.native.latest()
        selected_duration = None
        if spec.supports_trajectory:
            measured_start = {
                name: before["positions"][self.model.public_joint_map[name]]
                for name in target
            }
            timing = legal_action_duration(
                joints, measured_start, target, duration_s, timeout_s
            )
            selected_duration = timing["selected_duration_s"]
            self.evidence.record(
                "legal_action_timing",
                {
                    "group": group,
                    **timing,
                    "native_start_sequence": before["sequence"],
                    "native_start_source_ns": before["source_time_ns"],
                },
            )
        action = RobotAction(
            group, target, spec.unit, duration_s=selected_duration, timeout_s=timeout_s
        )
        self.evidence.record("submitted_action", action)
        handle = self.robot.submit(action)
        self.evidence.record(
            "command_acceptance",
            {"command_id": handle.command_id, "status": handle.status},
        )
        result = handle.wait(timeout_s=timeout_s + 2)
        self.evidence.record("command_feedback", result)
        self.record_native_motion(before, handle.command_id)
        if result.status != CommandStatus.SUCCEEDED:
            raise AcceptanceFailure(
                f"Native {group} command {result.status}: {result.message}"
            )
        return result

    def fk(self, snapshot):
        from lia_robots.models.computation import FKRequest

        frames = tuple(self.oracle.links)
        state = self.configuration(snapshot)
        measured_rad, _ = self.oracle.native_angles(snapshot)
        measured_rad = {name: measured_rad[name] for name in self.model.moving_joints}
        raw = self.robot.kinematics.fk_model_positions(
            measured_rad,
            frames,
            self.model.root_frame,
            limit_tolerance=self.tolerance.native_limit_rad,
        )
        public_raw = self.robot.fk(FKRequest(state, frames, self.model.root_frame))
        rounded_state = self.configuration(snapshot, rounded=True)
        rounded = self.robot.fk(FKRequest(rounded_state, frames, self.model.root_frame))
        _, half_steps = public_state_from_native(
            self.description,
            self.protocol,
            snapshot["native_joint_sample"]["positions"],
        )
        records = {}
        for frame in frames:
            native_pose = self.oracle.relative_pose(
                snapshot, frame, self.model.root_frame
            )
            position_error, rotation_error = pose_error(raw.poses[frame], native_pose)
            rounded_position, rounded_rotation = pose_error(
                rounded.poses[frame], native_pose
            )
            quantized_translation, quantized_rotation = quantization_bounds(
                self.oracle.source_urdf, frame, half_steps
            )
            item = records[frame] = {
                "native_pose": native_pose,
                "raw_fk_pose": _json(raw.poses[frame]),
                "raw_model_radians_include_measured_mimics": True,
                "unrounded_public_fk_pose": _json(public_raw.poses[frame]),
                "raw_translation_error_m": position_error,
                "raw_rotation_error_rad": rotation_error,
                "raw_tolerance_m": self.tolerance.fk_translation_m,
                "raw_tolerance_rad": self.tolerance.fk_rotation_rad,
                "rounded_device_fk_pose": _json(rounded.poses[frame]),
                "rounded_translation_error_m": rounded_position,
                "rounded_rotation_error_rad": rounded_rotation,
                "codec_half_count_translation_bound_m": quantized_translation,
                "codec_half_count_rotation_bound_rad": quantized_rotation,
            }
            mimic_steps = {
                name: self.tolerance.mimic_rad
                for name, joint in self.model.joints.items()
                if joint.mimic is not None
            }
            mimic_translation, mimic_rotation = quantization_bounds(
                self.oracle.source_urdf, frame, mimic_steps
            )
            item["declared_mimic_translation_bound_m"] = mimic_translation
            item["declared_mimic_rotation_bound_rad"] = mimic_rotation
            self.evidence.record("fk_frame", {"frame": frame, **item})
            if (
                position_error > self.tolerance.fk_translation_m
                or rotation_error > self.tolerance.fk_rotation_rad
            ):
                raise AcceptanceFailure(
                    f"Raw native FK disagrees: {frame}: "
                    f"{position_error} m, {rotation_error} rad"
                )
            if (
                rounded_position
                > self.tolerance.fk_translation_m
                + quantized_translation
                + mimic_translation
                or rounded_rotation
                > self.tolerance.fk_rotation_rad + quantized_rotation + mimic_rotation
            ):
                raise AcceptanceFailure(
                    f"Device count quantization exceeds declared geometric bound: {frame}"
                )
            # Explicit root/world transform check, independent of tested FK.
            world_fk = pose_dict(
                pose_matrix(snapshot["world_from_root"]) @ pose_matrix(raw.poses[frame])
            )
            world_error = pose_error(
                world_fk, snapshot["world_from_source_links"][frame]
            )
            if (
                world_error[0] > self.tolerance.fk_translation_m
                or world_error[1] > self.tolerance.fk_rotation_rad
            ):
                raise AcceptanceFailure(f"FK world localization mismatch: {frame}")
        if set(raw.poses) != set(frames):
            raise AcceptanceFailure("FK omitted a source frame")
        actual, pose_angles = self.oracle.native_angles(snapshot)
        independent = snapshot["native_joint_sample"]["positions"]
        joint_errors = {
            name: abs(independent[name] - pose_angles[name])
            for name in set(independent).intersection(pose_angles)
        }
        self.evidence.record("raw_joint_vs_native_link_angle", joint_errors)
        if any(
            value > self.tolerance.fk_rotation_rad for value in joint_errors.values()
        ):
            raise AcceptanceFailure(
                "Raw native joint values disagree with measured source-link rotations"
            )
        relations = {}
        for _, (_, joint) in self.oracle.parents.items():
            mimic = joint.find("mimic")
            if mimic is not None:
                relations[joint.get("name")] = {
                    "joint": mimic.get("joint"),
                    "multiplier": float(mimic.get("multiplier", 1)),
                    "offset": float(mimic.get("offset", 0)),
                }
        self.evidence.record(
            "native_mimic_measurements",
            {
                "angles_rad": {name: actual[name] for name in relations},
                "errors_rad": check_mimics(relations, actual, self.tolerance.mimic_rad),
                "tolerance_rad": self.tolerance.mimic_rad,
                "source": "raw broadcaster when present; otherwise actual relative native body poses",
            },
        )
        for group, required in self.required_frames.items():
            self.seen[group].update(required.intersection(records))

    def cameras(self):
        with self.case("rgb"):
            observed = self.robot.observe()
            declared = {
                stream.name
                for stream in self.description.streams
                if stream.name.startswith("camera.")
            }
            if not declared:
                raise AcceptanceFailure(
                    "Native acceptance requires declared RGB streams"
                )
            for name in declared:
                if name not in observed.samples:
                    raise AcceptanceFailure(f"Missing RGB frame: {name}")
                sample = observed.samples[name]
                frame = sample.payload
                pixels = np.frombuffer(frame.data, dtype=np.uint8)
                self.evidence.record(
                    "rgb",
                    {
                        "name": name,
                        "source_time_ns": sample.source_time_ns,
                        "width": frame.width,
                        "height": frame.height,
                        "step": frame.step,
                        "encoding": frame.encoding,
                        "pixel_std": float(pixels.std()),
                        "payload": frame.data,
                    },
                )
                if pixels.size != frame.height * frame.step or pixels.std() < 1:
                    raise AcceptanceFailure(
                        f"RGB frame is empty/uniform/malformed: {name}"
                    )

    def configurations(self):
        joints = {joint.name: joint for joint in self.description.joints}
        with self.case("fk_home"):
            home = self.snapshot("home")
            self.check_home(home)
            self.fk(home)
            self.snapshots.append(home)
            base = self.configuration(home, rounded=True).positions
        for index, scale in ((1, 0.07), (2, -0.09)):
            with self.case(f"fk_configuration_{index}"):
                target = {}
                for group, spec in self.description.groups.items():
                    for j, name in enumerate(spec.joint_names):
                        joint = joints[name]
                        change = (
                            (35 if index == 1 else 55)
                            if spec.unit == "count"
                            else scale
                        )
                        change *= 1 if j % 2 == 0 else -1
                        candidate = base[name] + change
                        if not joint.lower + 1e-5 <= candidate <= joint.upper - 1e-5:
                            candidate = base[name] - change
                        target[name] = min(joint.upper, max(joint.lower, candidate))
                    self.submit_positions(group, target)
                measured = self.snapshot(f"configuration-{index}")
                self.fk(measured)
                self.snapshots.append(measured)
        with self.case("frame_coverage"):
            check_coverage(
                self.required_frames,
                self.seen,
                self.oracle.links,
                self.snapshots[-1]["world_from_source_links"],
            )
            self.evidence.record(
                "coverage",
                {
                    "required": self.required_frames,
                    "measured": self.seen,
                    "source_links": self.oracle.links,
                },
            )

    def ik(self):
        from lia_robots.models.computation import IKRequest, Pose

        # Targets come only from native configuration 1. Holding every other
        # group at its native target state preserves the full assembly context.
        target_snapshot, seed_snapshot = self.snapshots[1], self.snapshots[2]
        with self.case("ik_native_target_seed_setup"):
            target_state = self.configuration(target_snapshot, rounded=True)
            seed_state = self.configuration(seed_snapshot, rounded=True)
            self.evidence.record(
                "native_target_seed_snapshots",
                {
                    "target": target_snapshot["artifact"],
                    "seed": seed_snapshot["artifact"],
                },
            )
        for group in ("left_arm", "right_arm"):
            frames = sorted(self.required_frames[group])
            for frame in frames:
                with self.case(f"ik_{group}_{frame}"):
                    for other in self.description.groups:
                        if other != group:
                            self.submit_positions(other, target_state.positions)
                    self.submit_positions(group, seed_state.positions)
                    start = self.snapshot("ik-seed-" + frame)
                    state = self.configuration(start)
                    target = Pose(**self.oracle.relative_pose(target_snapshot, frame))
                    active = self.robot.kinematics.adjustable_controls(
                        group, frame, self.model.root_frame
                    )
                    seed_deltas = check_alternate_seed(
                        start["native_joint_sample"]["positions"],
                        target_snapshot["native_joint_sample"]["positions"],
                        {self.model.public_joint_map[name] for name in active},
                        self.tolerance.partial_motion_rad,
                    )
                    self.evidence.record(
                        "ik_native_alternate_seed",
                        {
                            "control_deltas_rad": seed_deltas,
                            "minimum_max_delta_rad": self.tolerance.partial_motion_rad,
                            "native_seed_artifact": start["artifact"],
                            "native_target_artifact": target_snapshot["artifact"],
                            "native_seed_pose_residual": pose_error(
                                self.oracle.relative_pose(start, frame),
                                self.oracle.relative_pose(target_snapshot, frame),
                            ),
                        },
                    )
                    translation_tolerance = self.tolerance.ik_translation_m
                    request = IKRequest(
                        state=state,
                        group=group,
                        target_frame=frame,
                        target_pose=target,
                        reference_frame=self.model.root_frame,
                        constraint="pose",
                        seed_positions={
                            name: seed_state.positions[name] for name in active
                        },
                        translation_tolerance_m=translation_tolerance,
                        rotation_tolerance_rad=self.tolerance.ik_rotation_rad,
                        max_iterations=600,
                    )
                    self.evidence.record("ik_request_native_target", request)
                    solution = self.robot.ik(request)
                    self.evidence.record("ik_calculation", solution)
                    if not solution.success:
                        raise AcceptanceFailure(
                            f"Native reachable IK failed: {group}/{frame}: {solution.reason}"
                        )
                    self.evidence.record(
                        "ik_full_state_execution_contract",
                        check_ik_solution_state(
                            self.description, state, solution.state, active
                        ),
                    )
                    self.submit_positions(group, solution.state.positions)
                    reached = self.snapshot("ik-reached-" + frame)
                    residual = pose_error(
                        self.oracle.relative_pose(reached, frame), target
                    )
                    self.evidence.record(
                        "native_reached_residual",
                        {
                            "translation_m": residual[0],
                            "rotation_rad": residual[1],
                            "translation_tolerance_m": translation_tolerance,
                            "rotation_tolerance_rad": self.tolerance.ik_rotation_rad,
                            "rotation_constrained": True,
                        },
                    )
                    if (
                        residual[0] > translation_tolerance
                        or residual[1] > self.tolerance.ik_rotation_rad
                    ):
                        raise AcceptanceFailure(
                            f"Submitted IK misses native target: {frame}, {residual}"
                        )

    def moving_reference_ik(self):
        """Reach native root-in-TCP poses by moving each reference arm."""
        from lia_robots.models.computation import IKRequest, Pose

        target_snapshot, seed_snapshot = self.snapshots[1], self.snapshots[2]
        for group in ("left_arm", "right_arm"):
            with self.case("ik_moving_reference_" + group):
                target_state = self.configuration(target_snapshot, rounded=True)
                seed_state = self.configuration(seed_snapshot, rounded=True)
                for other in self.description.groups:
                    if other != group:
                        self.submit_positions(other, target_state.positions)
                self.submit_positions(group, seed_state.positions)
                start = self.snapshot("ik-moving-reference-seed-" + group)
                state = self.configuration(start)
                frame, reference = self.model.root_frame, self.model.tcp_frames[group]
                target = Pose(
                    **self.oracle.relative_pose(target_snapshot, frame, reference)
                )
                active = self.robot.kinematics.adjustable_controls(
                    group, frame, reference
                )
                if set(active) != set(self.description.groups[group].joint_names):
                    raise AcceptanceFailure(
                        "Moving-reference arm IK omitted physical reference controls"
                    )
                differences = check_alternate_seed(
                    start["native_joint_sample"]["positions"],
                    target_snapshot["native_joint_sample"]["positions"],
                    {self.model.public_joint_map[name] for name in active},
                    self.tolerance.partial_motion_rad,
                )
                seed_residual = pose_error(
                    self.oracle.relative_pose(start, frame, reference), target
                )
                self.evidence.record(
                    "native_moving_reference_target",
                    {
                        "target_frame": frame,
                        "reference_frame": reference,
                        "native_target_artifact": target_snapshot["artifact"],
                        "native_target_sha256": _sha(target_snapshot["artifact"]),
                        "native_seed_artifact": start["artifact"],
                        "target_pose": target,
                        "world_from_target": target_snapshot["world_from_source_links"][
                            frame
                        ],
                        "world_from_reference": target_snapshot[
                            "world_from_source_links"
                        ][reference],
                        "construction": "inverse(T_world_reference) @ T_world_target; native USD/PhysX source-link poses only",
                        "native_seed_pose_residual": seed_residual,
                        "control_deltas_rad": differences,
                        "minimum_max_delta_rad": self.tolerance.partial_motion_rad,
                    },
                )
                if (
                    seed_residual[0] <= self.tolerance.ik_translation_m
                    and seed_residual[1] <= self.tolerance.ik_rotation_rad
                ):
                    raise AcceptanceFailure(
                        "Moving-reference IK seed already satisfies the native target"
                    )
                request = IKRequest(
                    state=state,
                    group=group,
                    target_frame=frame,
                    target_pose=target,
                    reference_frame=reference,
                    constraint="pose",
                    seed_positions={
                        name: seed_state.positions[name] for name in active
                    },
                    translation_tolerance_m=self.tolerance.ik_translation_m,
                    rotation_tolerance_rad=self.tolerance.ik_rotation_rad,
                    max_iterations=600,
                )
                self.evidence.record("ik_request_native_target", request)
                solution = self.robot.ik(request)
                self.evidence.record("ik_calculation", solution)
                if not solution.success:
                    raise AcceptanceFailure(
                        f"Native moving-reference arm IK failed: {group}: {solution.reason}"
                    )
                self.evidence.record(
                    "ik_full_state_execution_contract",
                    check_ik_solution_state(
                        self.description, state, solution.state, active
                    ),
                )
                self.submit_positions(group, solution.state.positions)
                reached = self.snapshot("ik-moving-reference-reached-" + group)
                measured = self.oracle.relative_pose(reached, frame, reference)
                residual = pose_error(measured, target)
                self.evidence.record(
                    "native_reached_residual",
                    {
                        "target_frame": frame,
                        "reference_frame": reference,
                        "native_reached_artifact": reached["artifact"],
                        "measured_pose": measured,
                        "translation_m": residual[0],
                        "rotation_rad": residual[1],
                        "translation_tolerance_m": self.tolerance.ik_translation_m,
                        "rotation_tolerance_rad": self.tolerance.ik_rotation_rad,
                        "rotation_constrained": True,
                    },
                )
                if (
                    residual[0] > self.tolerance.ik_translation_m
                    or residual[1] > self.tolerance.ik_rotation_rad
                ):
                    raise AcceptanceFailure(
                        f"Submitted moving-reference IK misses native target: {group}, {residual}"
                    )

    def negative_computation(self):
        from dataclasses import replace
        from lia_robots.models.computation import FKRequest, IKRequest, Pose

        snapshot = self.snapshots[-1]
        with self.case("negative_computation_setup"):
            state = self.configuration(snapshot, rounded=True)
            frame = self.model.tcp_frames["left_arm"]
            target = Pose(**self.oracle.relative_pose(snapshot, frame))
        negatives = {
            "unknown_frame": lambda: self.robot.fk(
                FKRequest(state, ("illegal_frame",), self.model.root_frame)
            ),
            "unknown_reference": lambda: self.robot.fk(
                FKRequest(state, (frame,), "world_not_supplied")
            ),
            "wrong_model": lambda: self.robot.fk(
                FKRequest(
                    replace(state, model_version="foreign-version"),
                    (frame,),
                    self.model.root_frame,
                )
            ),
            "wrong_calibration": lambda: self.robot.fk(
                FKRequest(
                    replace(state, calibration_version="foreign"),
                    (frame,),
                    self.model.root_frame,
                )
            ),
            "wrong_unit": lambda: self.robot.fk(
                FKRequest(
                    replace(state, units={name: "m" for name in state.units}),
                    (frame,),
                    self.model.root_frame,
                )
            ),
            "missing_state": lambda: self.robot.fk(
                FKRequest(
                    replace(
                        state,
                        positions={
                            name: value
                            for name, value in state.positions.items()
                            if name != next(iter(state.positions))
                        },
                        units={
                            name: value
                            for name, value in state.units.items()
                            if name != next(iter(state.positions))
                        },
                    ),
                    (frame,),
                    self.model.root_frame,
                )
            ),
        }
        for name, operation in negatives.items():
            with self.case("negative_" + name):
                try:
                    operation()
                except (ValueError, TypeError) as error:
                    self.evidence.record(
                        "explicit_rejection",
                        {"error": str(error), "type": type(error).__name__},
                    )
                else:
                    raise AcceptanceFailure(
                        f"Illegal computation input was accepted: {name}"
                    )
        for group in ("left_arm", "right_arm"):
            with self.case("unreachable_" + group):
                request = IKRequest(
                    state,
                    group,
                    self.model.tcp_frames[group],
                    Pose((100.0, 100.0, 100.0), target.quaternion_xyzw),
                    self.model.root_frame,
                    max_iterations=100,
                )
                result = self.robot.ik(request)
                self.evidence.record("unreachable_result", result)
                if (
                    result.success
                    or result.translation_error_m <= self.tolerance.ik_translation_m
                ):
                    raise AcceptanceFailure(
                        "Unreachable native target falsely succeeded"
                    )

    def negative_submission(self):
        from dataclasses import replace
        from lia_robots.core.types import TimedTrajectory, TrajectoryPoint

        group = "left_arm"
        names = self.description.groups[group].joint_names
        observed = self.robot.observe()
        trajectory = TimedTrajectory(
            group=group,
            joint_names=names,
            points=(
                TrajectoryPoint(2.0, tuple(observed.positions[name] for name in names)),
            ),
            unit="rad",
            start_positions={name: observed.positions[name] for name in names},
            full_start_positions=dict(observed.positions),
            start_time_ns=observed.source_time_ns,
            clock_id=observed.clock_id,
            model_version=self.description.model_ref.version,
            calibration_version=self.description.calibration_version,
            timeout_s=15.0,
        )
        inactive = self.description.groups["right_arm"].joint_names[0]
        joint = next(item for item in self.description.joints if item.name == names[0])
        cases = {
            "foreign_model": replace(trajectory, model_version="foreign-assembly"),
            "foreign_calibration": replace(
                trajectory, calibration_version="foreign-installation"
            ),
            "foreign_clock": replace(trajectory, clock_id="foreign-source-clock"),
            "stale_start": replace(trajectory, start_time_ns=0),
            "different_group_start": replace(
                trajectory,
                start_positions={
                    **trajectory.start_positions,
                    names[0]: observed.positions[names[0]] + 0.2,
                },
            ),
            "different_inactive_body_start": replace(
                trajectory,
                full_start_positions={
                    **observed.positions,
                    inactive: observed.positions[inactive] + 0.2,
                },
            ),
            "exceeded_position_limit": replace(
                trajectory,
                points=(
                    TrajectoryPoint(
                        2.0,
                        (
                            joint.upper + 0.1,
                            *tuple(observed.positions[name] for name in names[1:]),
                        ),
                    ),
                ),
            ),
            "foreign_unit": replace(trajectory, unit="count"),
        }
        reasons = {
            "foreign_model": "model version",
            "foreign_calibration": "calibration version",
            "foreign_clock": "clock",
            "stale_start": "stale",
            "different_group_start": "start differs",
            "different_inactive_body_start": "full body start differs",
            "exceeded_position_limit": "outside",
            "foreign_unit": "must use",
        }
        for name, invalid in cases.items():
            with self.case("submission_reject_" + name):
                if name != "stale_start":
                    fresh = self.robot.observe()
                    invalid = replace(invalid, start_time_ns=fresh.source_time_ns)
                before = self.oracle.native.latest()
                self.evidence.record("invalid_submitted_trajectory", invalid)
                try:
                    self.robot.submit_trajectory(invalid)
                except (ValueError, TypeError, RuntimeError) as error:
                    if reasons[name] not in str(error):
                        raise AcceptanceFailure(
                            f"Invalid trajectory rejected for the wrong reason: {name}: {error}"
                        ) from error
                    self.evidence.record(
                        "explicit_submission_rejection",
                        {
                            "error": str(error),
                            "error_type": type(error).__name__,
                            "native_before_sequence": before["sequence"],
                        },
                    )
                else:
                    self.robot.stop("illegal trajectory unexpectedly accepted")
                    raise AcceptanceFailure(
                        f"Invalid execution input was accepted: {name}"
                    )

    def trajectories(self):
        from dataclasses import replace
        from lia_robots.models.computation import Pose
        from lia_robots.planning.types import CartesianWaypoint, TrajectoryRequest
        from lia_robots.core.types import (
            CommandStatus,
            TimedTrajectory,
            TrajectoryPoint,
        )

        for group in ("left_arm", "right_arm"):
            with self.case("cartesian_trajectory_" + group):
                # All waypoints are recorded native TCP poses, rather than
                # target poses generated by the FK implementation being checked.
                self.submit_positions(
                    group, self.configuration(self.snapshots[0], rounded=True).positions
                )
                start = self.snapshot("trajectory-start-" + group)
                observation = self.robot.observe()
                request = TrajectoryRequest(
                    state=self.configuration(start, rounded=True),
                    group=group,
                    target_frame=self.model.tcp_frames[group],
                    reference_frame=self.model.root_frame,
                    waypoints=tuple(
                        CartesianWaypoint(
                            index * 4.0,
                            Pose(
                                **self.oracle.relative_pose(
                                    snapshot, self.model.tcp_frames[group]
                                )
                            ),
                        )
                        for index, snapshot in enumerate(self.snapshots[1:], 1)
                    ),
                    start_time_ns=observation.source_time_ns,
                    clock_id=observation.clock_id,
                    translation_tolerance_m=self.tolerance.ik_translation_m,
                    rotation_tolerance_rad=self.tolerance.ik_rotation_rad,
                    timeout_s=60.0,
                )
                before = self.oracle.native.latest()
                self.evidence.record("cartesian_request", request)
                computed = self.robot.compute_trajectory(request)
                self.evidence.record("cartesian_calculation", computed)
                if not computed.success or computed.trajectory is None:
                    raise AcceptanceFailure(
                        f"Cartesian trajectory computation failed: {computed.message}"
                    )
                after_calculation = self.oracle.native.latest()
                motion_during_compute = max(
                    abs(
                        after_calculation["positions"][name] - before["positions"][name]
                    )
                    for name in self.description.groups[group].joint_names
                )
                self.evidence.record(
                    "calculation_does_not_execute",
                    {"raw_motion_rad": motion_during_compute},
                )
                if motion_during_compute > self.tolerance.stop_joint_rad:
                    raise AcceptanceFailure(
                        "Offline trajectory calculation moved the native robot"
                    )
                fresh = self.robot.observe()
                trajectory = replace(
                    computed.trajectory,
                    start_time_ns=fresh.source_time_ns,
                    clock_id=fresh.clock_id,
                )
                self.evidence.record("submitted_trajectory", trajectory)
                before = self.oracle.native.latest()
                submitted_wall = time.monotonic_ns()
                handle = self.robot.submit_trajectory(trajectory)
                self.evidence.record(
                    "trajectory_accepted",
                    {
                        "command_id": handle.command_id,
                        "status": handle.status,
                        "submitted_wall_ns": submitted_wall,
                        "submitted_source_ns": before["source_time_ns"],
                    },
                )
                result = handle.wait(timeout_s=trajectory.timeout_s + 2)
                self.evidence.record("trajectory_result", result)
                if result.status != CommandStatus.SUCCEEDED:
                    raise AcceptanceFailure(
                        f"Native Cartesian trajectory {result.status}: {result.message}"
                    )
                tracks = tracking_errors(
                    trajectory,
                    self.oracle.native.since(before["sequence"]),
                    before["source_time_ns"],
                )
                path = self.evidence.output / ("tracking-" + group + ".json")
                _write(path, tracks)
                max_error = max(max(item["errors_rad"].values()) for item in tracks)
                self.evidence.record(
                    "native_tracking",
                    {
                        "artifact": path.resolve(),
                        "samples": len(tracks),
                        "max_joint_error_rad": max_error,
                        "tolerance_rad": self.tolerance.tracking_joint_rad,
                    },
                )
                if max_error > self.tolerance.tracking_joint_rad:
                    raise AcceptanceFailure(
                        f"Native trajectory tracking exceeds tolerance: {max_error}"
                    )
                reached = self.snapshot("trajectory-reached-" + group)
                residual = pose_error(
                    self.oracle.relative_pose(reached, self.model.tcp_frames[group]),
                    request.waypoints[-1].pose,
                )
                self.evidence.record(
                    "native_cartesian_endpoint",
                    {
                        "translation_error_m": residual[0],
                        "rotation_error_rad": residual[1],
                        "tolerance_m": self.tolerance.ik_translation_m,
                        "tolerance_rad": self.tolerance.ik_rotation_rad,
                    },
                )
                if (
                    residual[0] > self.tolerance.ik_translation_m
                    or residual[1] > self.tolerance.ik_rotation_rad
                ):
                    raise AcceptanceFailure(
                        f"Native Cartesian endpoint differs: {residual}"
                    )

        for operation in ("cancel", "timeout", "stop"):
            with self.case("execution_" + operation):
                group = "left_arm"
                measured = self.robot.observe()
                names = self.description.groups[group].joint_names
                specs = {joint.name: joint for joint in self.description.joints}
                end = dict(measured.positions)
                first = names[0]
                delta = 0.25 if end[first] + 0.25 <= specs[first].upper else -0.25
                end[first] += delta
                trajectory = TimedTrajectory(
                    group=group,
                    joint_names=names,
                    points=(TrajectoryPoint(4.0, tuple(end[name] for name in names)),),
                    unit="rad",
                    start_positions={name: measured.positions[name] for name in names},
                    full_start_positions=dict(measured.positions),
                    start_time_ns=measured.source_time_ns,
                    clock_id=measured.clock_id,
                    model_version=self.description.model_ref.version,
                    calibration_version=self.description.calibration_version,
                    timeout_s=6.0 if operation == "timeout" else 15.0,
                )
                before = self.oracle.native.latest()
                self.evidence.record("submitted_trajectory", trajectory)
                started = time.monotonic()
                handle = self.robot.submit_trajectory(trajectory)
                sample = self.wait_partial_motion(before, group, handle)
                self.evidence.record(
                    "partial_execution",
                    {
                        "command_id": handle.command_id,
                        "status": handle.status,
                        "native_sequence": sample["sequence"],
                        "native_delta_rad": sample["positions"][first]
                        - before["positions"][first],
                    },
                )
                if (
                    abs(sample["positions"][first] - before["positions"][first])
                    < self.tolerance.partial_motion_rad
                ):
                    raise AcceptanceFailure(
                        "Cancellation/stop/timeout did not occur during actual partial native motion"
                    )
                if operation != "timeout":
                    if operation == "cancel":
                        handle.cancel()
                    else:
                        self.robot.stop("native acceptance partial execution stop")
                else:
                    from simulation_interfaces.msg import SimulationState

                    self.oracle.control.set_state(SimulationState.STATE_PAUSED)
                    try:
                        try:
                            handle.wait(timeout_s=0.25)
                        except TimeoutError as error:
                            self.evidence.record(
                                "caller_wait_timeout",
                                {
                                    "error": str(error),
                                    "caller_wall_timeout_s": 0.25,
                                    "command_wall_deadline_s": trajectory.timeout_s,
                                    "command_status": handle.status,
                                },
                            )
                        else:
                            raise AcceptanceFailure(
                                "Paused in-flight trajectory unexpectedly completed during caller wait"
                            )
                        remaining = max(
                            0.001,
                            trajectory.timeout_s + 0.3 - (time.monotonic() - started),
                        )
                        try:
                            handle.wait(timeout_s=remaining)
                        except TimeoutError:
                            # A paused native controller may need the next
                            # physics update to acknowledge the timeout cancel.
                            self.evidence.record(
                                "deadline_waiting_for_native_ack",
                                {
                                    "wall_elapsed_s": time.monotonic() - started,
                                    "status": handle.status,
                                },
                            )
                    finally:
                        self.oracle.control.set_state(SimulationState.STATE_PLAYING)
                result = handle.wait(timeout_s=12)
                self.evidence.record(
                    "execution_final",
                    {"result": result, "elapsed_wall_s": time.monotonic() - started},
                )
                expected = (
                    {CommandStatus.FAILED, CommandStatus.CANCELLED}
                    if operation == "timeout"
                    else {CommandStatus.CANCELLED}
                )
                if result.status not in expected:
                    raise AcceptanceFailure(
                        f"{operation} returned unexpected command result: {result}"
                    )
                if operation == "timeout" and time.monotonic() - started > 10:
                    raise AcceptanceFailure("Command wall deadline was not bounded")
                self.stationary(group, operation)
                # A timed-out device goal can latch a stop-required fault.
                self.robot.stop("native acceptance deadline acknowledged")

    def wait_source_motion(self, before, seconds, handle=None, *, timeout_s=15):
        deadline = time.monotonic() + timeout_s
        sample = before
        while sample["source_time_ns"] - before["source_time_ns"] < seconds * 1e9:
            if time.monotonic() >= deadline:
                raise AcceptanceFailure(
                    "Native source clock failed to advance within wall deadline"
                )
            if handle is not None and handle.done:
                raise AcceptanceFailure(
                    "Command ended before the partial execution measurement"
                )
            sample = self.oracle.native.latest(
                after_sequence=sample["sequence"], timeout_s=min(2, timeout_s)
            )
        return sample

    def wait_partial_motion(
        self, before, group, handle, *, duration_s=4.0, timeout_s=15.0
    ):
        from lia_robots.core.types import CommandStatus

        name = self.description.groups[group].joint_names[0]
        native_name = self.model.public_joint_map[name]
        records = []
        path = (
            self.evidence.output / "motion" / ("partial-" + handle.command_id + ".json")
        )
        bounds = {
            "native_joint": native_name,
            "minimum_displacement_rad": self.tolerance.partial_motion_rad,
            "minimum_source_s": 0.7,
            "maximum_source_s": duration_s * 0.5,
            "goal_source_duration_s": duration_s,
            "wall_timeout_s": timeout_s,
            "scope": "actual measured displacement and RUNNING status before half the goal duration; no predicted FK motion",
        }
        try:
            return wait_native_partial_motion(
                self.oracle.native,
                before,
                native_name,
                self.tolerance.partial_motion_rad,
                is_done=lambda: handle.done,
                is_running=lambda: handle.status == CommandStatus.RUNNING,
                maximum_source_s=bounds["maximum_source_s"],
                wall_timeout_s=timeout_s,
                on_sample=records.append,
            )
        finally:
            _write(
                path,
                {
                    "bounds": bounds,
                    "before_native_sample": before,
                    "samples": records,
                    "command_id": handle.command_id,
                    "raw_feedback_artifact": self.oracle.native.path.resolve(),
                },
            )
            self.evidence.record(
                "measured_partial_motion_trigger",
                {
                    "artifact": path.resolve(),
                    "sha256": _sha(path),
                    "bounds": bounds,
                    "samples": len(records),
                    "last": records[-1] if records else None,
                },
            )

    def stationary(self, group, reason):
        first = self.oracle.native.latest()
        later = self.wait_source_motion(first, 0.6)
        errors = {
            name: abs(later["positions"][name] - first["positions"][name])
            for name in self.description.groups[group].joint_names
        }
        self.evidence.record(
            "native_stop_measurement",
            {
                "reason": reason,
                "errors_rad": errors,
                "source_interval_ns": later["source_time_ns"] - first["source_time_ns"],
                "tolerance_rad": self.tolerance.stop_joint_rad,
            },
        )
        if max(errors.values()) > self.tolerance.stop_joint_rad:
            raise AcceptanceFailure(
                f"Native {group} kept moving after {reason}: {errors}"
            )

    def reset_native(self, robot, seed, name):
        """Fence both direct and daemon Inspect resets using independent raw q."""
        native, control = self.oracle.native, self.oracle.control
        baseline = native.latest()
        robot.close()
        if seed is not None:
            control.set_seed(seed)
        started = time.monotonic()
        path = self.evidence.output / "reset-fences" / (name + ".json")
        fence = {
            "status": "running",
            "seed": seed,
            "wall_timeout_s": 30.0,
            "reset_requested_monotonic_ns": int(started * 1e9),
            "before_native_sample": baseline,
            "ready_native_sample": None,
            "required_moving_joints": sorted(self.model.moving_joints),
            "observed_samples": [],
            "raw_feedback_artifact": native.path.resolve(),
            "scope": "new raw native source epoch and complete measured moving-joint state before freezing",
        }
        try:
            control.reset()
            fence["reset_service_elapsed_s"] = time.monotonic() - started
            fence["ready_native_sample"] = wait_native_reset(
                native,
                baseline,
                self.model.moving_joints,
                wall_start_s=started,
                on_sample=fence["observed_samples"].append,
            )
            robot.__enter__()
            if time.monotonic() - started >= 30.0:
                raise AcceptanceFailure(
                    "Native reset wall deadline expired during connection readiness"
                )
            fence["status"] = "passed"
        except BaseException as error:
            fence.update(
                status="failed", error=str(error), error_type=type(error).__name__
            )
            raise
        finally:
            fence["wall_elapsed_s"] = time.monotonic() - started
            _write(path, fence)
            ready = fence["ready_native_sample"]
            self.evidence.record(
                "native_reset_readiness",
                {
                    "artifact": path.resolve(),
                    "sha256": _sha(path),
                    "status": fence["status"],
                    "seed": seed,
                    "wall_timeout_s": 30.0,
                    "wall_elapsed_s": fence["wall_elapsed_s"],
                    "baseline_sequence": baseline["sequence"],
                    "baseline_epoch": baseline["epoch"],
                    "baseline_source_time_ns": baseline["source_time_ns"],
                    "ready_sequence": None if ready is None else ready["sequence"],
                    "ready_epoch": None if ready is None else ready["epoch"],
                    "ready_source_time_ns": None
                    if ready is None
                    else ready["source_time_ns"],
                },
            )
        return fence

    def reset_pause(self, seed):
        from simulation_interfaces.msg import SimulationState

        control, native = self.oracle.control, self.oracle.native
        with self.case("pause_step"):
            control.set_state(SimulationState.STATE_PAUSED)
            before = native.quiescent()
            # A bounded reader timeout proves no time sample was emitted while
            # paused; manual step then produces genuinely fresh native feedback.
            try:
                native.latest(after_sequence=before["sequence"], timeout_s=0.25)
            except TimeoutError:
                pass
            else:
                raise AcceptanceFailure("Native state advanced during scene pause")
            control.step(4)
            after = native.latest(after_sequence=before["sequence"])
            self.evidence.record(
                "native_manual_step", {"before": before, "after": after}
            )
            if after["source_time_ns"] <= before["source_time_ns"]:
                raise AcceptanceFailure(
                    "Manual simulation step failed to advance source time"
                )
            control.set_state(SimulationState.STATE_PLAYING)
        with self.case("reset_seed_repeat"):
            snapshots = []
            old = native.latest()
            for index in range(2):
                self.reset_native(self.robot, seed, f"reset-{index}")
                snapshot = self.snapshot(f"reset-{index}")
                snapshots.append(snapshot)
            errors = {
                name: abs(
                    snapshots[0]["native_joint_sample"]["positions"][name]
                    - snapshots[1]["native_joint_sample"]["positions"][name]
                )
                for name in self.model.independent_joints
            }
            self.evidence.record(
                "native_reset_repeat",
                {
                    "seed": seed,
                    "joint_errors_rad": errors,
                    "before_epoch": old["epoch"],
                    "after_epochs": [s["epoch"] for s in snapshots],
                    "before_source_ns": old["source_time_ns"],
                    "after_source_ns": [s["source_time_ns"] for s in snapshots],
                    "tolerance_rad": self.tolerance.native_joint_rad,
                },
            )
            if max(errors.values()) > self.tolerance.native_joint_rad:
                raise AcceptanceFailure(
                    "Repeated seeded reset did not reproduce native joint state"
                )
            if (
                snapshots[0]["epoch"] <= old["epoch"]
                or snapshots[1]["epoch"] <= snapshots[0]["epoch"]
            ):
                raise AcceptanceFailure(
                    "Scene reset did not clear the measured source epoch"
                )

    def inspect_eval(self, body, path, seed, *, mode):
        from inspect_robots.conformance import assert_embodiment_conformant
        from inspect_robots.eval import eval as evaluate
        from inspect_robots.log import read_eval_log
        from inspect_robots.policy import PolicyConfig, PolicyInfo
        from inspect_robots.scene import Scene
        from inspect_robots.rollout import derive_seed
        from inspect_robots.scorer import Score
        from inspect_robots.task import Task
        from inspect_robots.types import Action, ActionChunk
        from lia_robots.core.episode import EpisodeSetup
        from .robots import embodiment_class

        run = self

        class WorkflowComplete:
            name = "native_arm_motion_completed"

            def __call__(scorer, trial, target):
                native = run.oracle.native.latest()["positions"]
                baseline = resets[-1]["native_positions_rad"]
                moved = [
                    abs(
                        native[run.description.groups[group].joint_names[0]]
                        - baseline[run.description.groups[group].joint_names[0]]
                    )
                    for group in ("left_arm", "right_arm")
                ]
                return Score(
                    value=float(
                        all(
                            delta >= run.tolerance.partial_motion_rad for delta in moved
                        )
                    )
                )

        class MeasuredMotion:
            config = PolicyConfig()

            def __init__(self, info, description):
                self.info = PolicyInfo(
                    "native_measured_motion", info.action_space, info.observation_space
                )
                self.low, self.high = info.action_space.low, info.action_space.high
                self.names = tuple(joint.name for joint in description.joints)
                self.move_indices = [
                    self.names.index(description.groups[group].joint_names[0])
                    for group in ("left_arm", "right_arm")
                ]
                self.actions = 0

            def reset(self, scene):
                self.actions = 0

            def act(self, observation):
                values = np.clip(
                    observation.state["joint_position"], self.low, self.high
                ).copy()
                for index in self.move_indices:
                    values[index] += (
                        0.025 if values[index] + 0.025 <= self.high[index] else -0.025
                    )
                self.actions += 1
                return ActionChunk((Action(values),))

        resets = []

        def prepare(robot, scene, *, seed=None):
            fence = self.reset_native(
                robot, seed, f"inspect-{mode}-reset-{len(resets)}"
            )
            measured = self.oracle.snapshot(f"inspect-{mode}-reset-{len(resets)}")
            resets.append(
                {
                    "seed": seed,
                    "artifact": measured["artifact"],
                    "epoch": measured["epoch"],
                    "source_time_ns": measured["source_time_ns"],
                    "reset_readiness_wall_elapsed_s": fence["wall_elapsed_s"],
                    "native_positions_rad": dict(
                        measured["native_joint_sample"]["positions"]
                    ),
                }
            )

        hook = EpisodeSetup(
            prepare,
            is_simulated=True,
            capabilities=frozenset({"auto_reset", "resettable", "seedable"}),
        )
        embodiment = embodiment_class(self.description.robot_type)(
            body, prepare_scene=hook, control_hz=0.5
        )
        try:
            assert_embodiment_conformant(embodiment.info)
            for _ in range(2):
                embodiment.reset(
                    Scene("reset-probe", "Hold after the same seeded reset"), seed=seed
                )
            eval_scene = Scene("native-motion", "Move the measured native arm pose")
            trial_seed = derive_seed(seed, eval_scene.init_seed, 0)
            logs = evaluate(
                Task(
                    "lia_native_" + mode, [eval_scene], WorkflowComplete(), max_steps=2
                ),
                MeasuredMotion(embodiment.info, self.description),
                embodiment,
                log_dir=str(path),
                seed=seed,
                fail_on_error=True,
                store_frames=True,
                environment_id=self.description.robot_id,
                environment_revision=self.description.model_ref.version,
            )
            actual_logs = [
                p
                for p in Path(path).rglob("*.json")
                if p.is_file() and not p.name.endswith(".live.json")
            ]
            persisted = []
            for candidate in actual_logs:
                value = json.loads(candidate.read_text())
                if value.get("version") == 1 and "eval" in value and "samples" in value:
                    parsed = read_eval_log(str(candidate))
                    if parsed.eval.task == "lia_native_" + mode:
                        persisted.append(candidate.resolve())
            if (
                len(logs) != 1
                or logs[0].status != "success"
                or logs[0].stats.total_steps != 2
                or not persisted
                or len(resets) < 3
                or any(record["seed"] != seed for record in resets[:2])
                or resets[-1]["seed"] != trial_seed
            ):
                raise AcceptanceFailure(
                    "Native Inspect conformance/reset/seed/eval log gate failed"
                )
            self.evidence.record(
                "inspect_eval",
                {
                    "mode": mode,
                    "status": logs[0].status,
                    "steps": logs[0].stats.total_steps,
                    "actual_log_paths": persisted,
                    "declared_control_hz": 0.5,
                    "eval_seed": seed,
                    "framework_derived_trial_seed": trial_seed,
                    "log_sha256": {str(p): _sha(p) for p in persisted},
                    "reset_evidence": resets,
                    "capabilities": sorted(embodiment.info.capabilities),
                    "is_simulated": embodiment.info.is_simulated,
                    "scope": "real Inspect evaluation and actuation workflow; no manipulation task claim",
                },
            )
            measured = self.snapshot("inspect-" + mode + "-reached")
            deltas = {
                group: measured["native_joint_sample"]["positions"][
                    self.description.groups[group].joint_names[0]
                ]
                - resets[-1]["native_positions_rad"][
                    self.description.groups[group].joint_names[0]
                ]
                for group in ("left_arm", "right_arm")
            }
            self.evidence.record(
                "inspect_native_reached",
                {
                    "artifact": measured["artifact"],
                    "measured_arm_motion_rad": deltas,
                    "minimum_motion_rad": self.tolerance.partial_motion_rad,
                },
            )
            if any(
                abs(delta) < self.tolerance.partial_motion_rad
                for delta in deltas.values()
            ):
                raise AcceptanceFailure(
                    "Inspect eval completed without actual measured arm movement"
                )
        finally:
            embodiment.close()

    def collision_planning(self):
        """Actual backend free/blocked scenes, with complete inactive body state."""
        from dataclasses import replace
        from lia_robots.models.computation import Pose
        from lia_robots.planning.types import (
            BoxObstacle,
            EnvironmentSnapshot,
            PlanRequest,
        )
        from lia_robots.core.types import CommandStatus

        source, _, _, _ = _urdf(self.oracle.source_urdf)
        collision_links = {
            link.get("name")
            for link in source.findall("link")
            if link.find("collision") is not None
        }
        if not collision_links:
            raise AcceptanceFailure(
                "Native fixed assembly has no collision geometry to validate"
            )
        for group, other_hand in (
            ("left_arm", "right_hand"),
            ("right_arm", "left_hand"),
        ):
            with self.case("collision_backend_" + group), self.preserve_verifier():
                for control_group in self.description.groups:
                    self.submit_positions(
                        control_group,
                        self.configuration(self.snapshots[0], rounded=True).positions,
                    )
                start = self.snapshot("collision-start-" + group)
                state = self.configuration(start, rounded=True)
                observed = self.robot.observe()
                free = EnvironmentSnapshot(
                    reference="native-acceptance-free",
                    version=_sha(start["artifact"]),
                    root_frame=self.model.root_frame,
                    world_from_root=Pose(**start["world_from_root"]),
                    obstacles=(
                        BoxObstacle(
                            "explicit_far_obstacle",
                            (0.1, 0.1, 0.1),
                            Pose((10.0, 10.0, 10.0), (0.0, 0.0, 0.0, 1.0)),
                        ),
                    ),
                )
                request = PlanRequest(
                    state=state,
                    group=group,
                    target_frame=self.model.tcp_frames[group],
                    target_pose=Pose(
                        **self.oracle.relative_pose(
                            self.snapshots[1], self.model.tcp_frames[group]
                        )
                    ),
                    reference_frame=self.model.root_frame,
                    environment=free,
                    start_time_ns=observed.source_time_ns,
                    clock_id=observed.clock_id,
                    translation_tolerance_m=self.tolerance.ik_translation_m,
                    rotation_tolerance_rad=self.tolerance.ik_rotation_rad,
                )
                self.evidence.record("collision_free_request", request)
                result = self.robot.plan(request)
                self.evidence.record("collision_free_calculation", result)
                if (
                    not result.success
                    or result.trajectory is None
                    or not result.path_checks
                    or not collision_links <= set(result.checked_links)
                    or any(not check.valid for check in result.path_checks)
                    or result.environment_version != free.version
                ):
                    raise AcceptanceFailure(
                        "Actual collision planner did not validate the complete fixed assembly"
                    )
                planner = self.collision_verifier()
                self.evidence.record(
                    "independent_fcl_verifier_provenance",
                    {
                        "artifact_dir": planner.artifact_dir,
                        "metadata": planner.metadata,
                        "backend_version": planner.backend_version,
                    },
                )
                # An obstacle around an inactive hand must invalidate the scene
                # even though only the other arm is being planned.
                link = native_hand_collision_link(
                    self.model,
                    self.description,
                    self.oracle.parents,
                    collision_links,
                    other_hand,
                )
                blocked = replace(
                    free,
                    reference="native-inactive-hand-blocked",
                    version=free.version + "-blocked",
                    obstacles=(
                        BoxObstacle(
                            "inactive_hand_obstacle",
                            (0.3, 0.3, 0.3),
                            Pose(**start["world_from_source_links"][link]),
                        ),
                    ),
                )
                blocked_request = replace(request, environment=blocked)
                blocked_check = planner.check_state(state, blocked)
                self.evidence.record(
                    "inactive_body_native_obstacle_collision_check", blocked_check
                )
                if blocked_check.valid or not blocked_check.contacts:
                    raise AcceptanceFailure(
                        "Full-body backend collision check ignored inactive hand geometry"
                    )
                self.evidence.record("collision_blocked_request", blocked_request)
                blocked_result = self.robot.plan(blocked_request)
                self.evidence.record("collision_blocked_calculation", blocked_result)
                if blocked_result.success:
                    raise AcceptanceFailure(
                        "Planner ignored a measured obstacle around the inactive hand"
                    )
                fresh = self.robot.observe()
                start_delta = {
                    name: abs(fresh.positions[name] - state.positions[name])
                    for name in state.positions
                }
                self.evidence.record(
                    "full_body_submission_rebase",
                    {
                        "errors_in_public_units": start_delta,
                        "reason": "planning/calculation time elapsed; caller checked complete start equality before refreshing source time",
                    },
                )
                if any(
                    start_delta[name]
                    > (1.0 if spec.unit == "count" else self.tolerance.stop_joint_rad)
                    for spec in self.description.groups.values()
                    for name in spec.joint_names
                ):
                    raise AcceptanceFailure(
                        "Actual body changed during collision planning; refusing to rebase"
                    )
                trajectory = replace(
                    result.trajectory,
                    start_time_ns=fresh.source_time_ns,
                    clock_id=fresh.clock_id,
                )
                # Caller owns the environment version guard. Persist the exact
                # checked snapshot alongside the submitted calculation identity.
                if trajectory.environment_version != free.version:
                    raise AcceptanceFailure(
                        "Planned trajectory lost its caller-owned environment version"
                    )
                self.evidence.record("submitted_collision_trajectory", trajectory)
                before = self.oracle.native.latest()
                executed = self.robot.submit_trajectory(trajectory).wait(
                    timeout_s=trajectory.timeout_s + 2
                )
                self.evidence.record("collision_plan_execution", executed)
                if executed.status != CommandStatus.SUCCEEDED:
                    raise AcceptanceFailure(
                        f"Native collision plan execution failed: {executed}"
                    )
                self.check_raw_native_path(
                    planner,
                    state,
                    free,
                    self.oracle.native.since(before["sequence"]),
                    "moveit-" + group,
                )
                reached = self.snapshot("collision-reached-" + group)
                residual = pose_error(
                    self.oracle.relative_pose(reached, self.model.tcp_frames[group]),
                    request.target_pose,
                )
                self.evidence.record(
                    "native_collision_plan_endpoint",
                    {
                        "translation_error_m": residual[0],
                        "rotation_error_rad": residual[1],
                        "tolerance_m": self.tolerance.ik_translation_m,
                        "tolerance_rad": self.tolerance.ik_rotation_rad,
                        "scope": "backend full-body collision samples and independently measured native endpoint",
                    },
                )
                if (
                    residual[0] > self.tolerance.ik_translation_m
                    or residual[1] > self.tolerance.ik_rotation_rad
                ):
                    raise AcceptanceFailure(
                        "Native collision plan reached the wrong TCP"
                    )

    def collision_verifier(self):
        if self._verifier is None:
            from lia_robots.planning.moveit import MoveItPlanner

            self._verifier = MoveItPlanner(
                self.robot.planning_context,
                output=self.evidence.output / "backends" / "native-fcl-verifier",
            )
        return self._verifier

    def close(self):
        if self._verifier is not None:
            self._verifier.close()
            self._verifier = None

    @contextmanager
    def preserve_verifier(self):
        try:
            yield
        finally:
            if self._verifier is not None:
                self.persist_backend(self._verifier, "native-fcl-verifier")

    def persist_backend(self, planner, label):
        destination = self.evidence.output / "backends" / label
        if planner.artifact_dir.resolve() != destination.resolve():
            shutil.copytree(planner.artifact_dir, destination, dirs_exist_ok=True)
        self.evidence.record(
            "persistent_backend_artifacts",
            {
                "backend": label,
                "directory": destination.resolve(),
                "backend_version": planner.backend_version,
                "metadata": planner.metadata,
                "sha256": {
                    str(path.relative_to(destination)): _sha(path)
                    for path in destination.rglob("*")
                    if path.is_file()
                },
            },
        )

    def check_raw_native_path(
        self, verifier, initial_state, environment, samples, label
    ):
        from moveit_msgs.srv import GetStateValidity
        from lia_robots.planning.types import CollisionCheck

        if not samples:
            raise AcceptanceFailure(
                "Native collision verification requires actual execution samples"
            )
        budget = native_fcl_budget(len(samples))
        started = time.monotonic()
        deadline = started + budget["wall_budget_s"]
        path = self.evidence.output / (label + "-native-fcl.json")
        journal_path = path.with_suffix(".jsonl")
        records = []
        timings = {
            "environment_apply_s": 0.0,
            "raw_state_s": 0.0,
            "validity_service_s": 0.0,
            "journal_write_s": 0.0,
        }
        payload = {
            "environment": environment,
            "native_samples": len(samples),
            "checks": records,
            "budget": budget,
            "timings_s": timings,
            "exact_check_journal": journal_path.resolve(),
            "scope": "every received raw execution sample; full native radians without count rounding or generated mimics; "
            "exact FCL source meshes and declared model exclusions; no continuous swept-mesh guarantee",
        }
        initial_write = time.monotonic()
        _write(path, payload)
        timings["initial_json_write_s"] = time.monotonic() - initial_write
        attempted = None
        try:
            with verifier._lock, journal_path.open("w", buffering=1) as journal:
                environment_started = time.monotonic()
                try:
                    verifier._apply_environment(initial_state, environment)
                finally:
                    timings["environment_apply_s"] = (
                        time.monotonic() - environment_started
                    )
                for sample in samples:
                    attempted = sample
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise AcceptanceFailure(
                            "Native FCL execution verification wall deadline expired"
                        )
                    raw_started = time.monotonic()
                    try:
                        message = raw_native_robot_state(self.model, sample)
                    finally:
                        raw_elapsed = time.monotonic() - raw_started
                        timings["raw_state_s"] += raw_elapsed
                    service_started = time.monotonic()
                    try:
                        response = verifier._call(
                            "valid",
                            GetStateValidity.Request(
                                robot_state=message, group_name=""
                            ),
                            min(budget["maximum_service_call_s"], remaining),
                        )
                    finally:
                        service_elapsed = time.monotonic() - service_started
                        timings["validity_service_s"] += service_elapsed
                    check = CollisionCheck(
                        response.valid,
                        tuple(
                            (item.contact_body_1, item.contact_body_2)
                            for item in response.contacts
                        ),
                        tuple(verifier.metadata["collision_links"]),
                        environment.reference,
                        environment.version,
                    )
                    record = {
                        "sequence": sample["sequence"],
                        "source_time_ns": sample["source_time_ns"],
                        "epoch": sample["epoch"],
                        "raw_joint_names": list(message.joint_state.name),
                        "raw_positions_rad": list(message.joint_state.position),
                        "check": check,
                        "timings_s": {
                            "raw_state_s": raw_elapsed,
                            "validity_service_s": service_elapsed,
                        },
                    }
                    records.append(record)
                    journal_started = time.monotonic()
                    journal.write(
                        json.dumps(
                            _json(record), separators=(",", ":"), allow_nan=False
                        )
                        + "\n"
                    )
                    timings["journal_write_s"] += time.monotonic() - journal_started
                    if not check.valid:
                        raise AcceptanceFailure(
                            "Actual native executed path intersects its explicit full-body FCL world"
                        )
                    if time.monotonic() >= deadline:
                        raise AcceptanceFailure(
                            "Native FCL execution verification wall deadline expired"
                        )
        except BaseException as error:
            payload["error"] = {"type": type(error).__name__, "message": str(error)}
            payload["last_attempted_native_sample"] = (
                {key: attempted[key] for key in ("sequence", "source_time_ns", "epoch")}
                if attempted is not None
                else None
            )
            raise
        finally:
            timings["validation_wall_s"] = time.monotonic() - started
            payload["exact_check_journal_sha256"] = (
                _sha(journal_path) if journal_path.exists() else None
            )
            final_started = time.monotonic()
            _write(path, payload)
            final_write_s = time.monotonic() - final_started
            self.evidence.record(
                "native_executed_fcl_checks",
                {
                    "artifact": path.resolve(),
                    "sha256": _sha(path),
                    "exact_check_journal": journal_path.resolve(),
                    "exact_check_journal_sha256": payload["exact_check_journal_sha256"],
                    "samples": len(records),
                    "captured_samples": len(samples),
                    "budget": budget,
                    "timings_s": {**timings, "final_json_write_s": final_write_s},
                    "environment_version": environment.version,
                    "scope": payload["scope"],
                    "error": payload.get("error"),
                },
            )

    def curobo_planning(self):
        from dataclasses import replace
        from lia_robots.models.computation import Pose
        from lia_robots.planning.types import (
            BoxObstacle,
            EnvironmentSnapshot,
            PlanRequest,
        )
        from lia_robots.core.types import CommandStatus

        source, _, _, _ = _urdf(self.oracle.source_urdf)
        collision_links = {
            link.get("name")
            for link in source.findall("link")
            if link.find("collision") is not None
        }
        for group in ("left_arm", "right_arm"):
            with self.case("curobo_native_" + group), self.preserve_verifier():
                for control_group in self.description.groups:
                    self.submit_positions(
                        control_group,
                        self.configuration(self.snapshots[0], rounded=True).positions,
                    )
                start = self.snapshot("curobo-start-" + group)
                state = self.configuration(start, rounded=True)
                observation = self.robot.observe()
                environment = EnvironmentSnapshot(
                    reference="native-curobo-" + group,
                    version=_sha(start["artifact"]),
                    root_frame=self.model.root_frame,
                    world_from_root=Pose(**start["world_from_root"]),
                    obstacles=(
                        BoxObstacle(
                            "explicit_curobo_world_box",
                            (0.1, 0.1, 0.1),
                            Pose((10.0, 10.0, 10.0), (0.0, 0.0, 0.0, 1.0)),
                        ),
                    ),
                )
                request = PlanRequest(
                    state=state,
                    group=group,
                    target_frame=self.model.tcp_frames[group],
                    target_pose=Pose(
                        **self.oracle.relative_pose(
                            self.snapshots[1], self.model.tcp_frames[group]
                        )
                    ),
                    reference_frame=self.model.root_frame,
                    environment=environment,
                    backend="curobo",
                    planning_time_s=60.0,
                    start_time_ns=observation.source_time_ns,
                    clock_id=observation.clock_id,
                    translation_tolerance_m=self.tolerance.ik_translation_m,
                    rotation_tolerance_rad=self.tolerance.ik_rotation_rad,
                )
                self.evidence.record("curobo_native_request", request)
                result = self.robot.plan(request)
                planner = self.collision_verifier()
                self.evidence.record("curobo_native_calculation", result)
                if (
                    not result.success
                    or result.trajectory is None
                    or result.backend != "curobo"
                    or not result.path_checks
                    or any(not check.valid for check in result.path_checks)
                    or not collision_links <= set(result.checked_links)
                    or result.environment_version != environment.version
                ):
                    raise AcceptanceFailure(
                        "Actual cuRobo did not validate its complete native fixed assembly/world"
                    )
                fresh = self.robot.observe()
                deltas = {
                    name: abs(fresh.positions[name] - state.positions[name])
                    for name in state.positions
                }
                self.evidence.record(
                    "curobo_full_start_rebase",
                    {
                        "errors_in_public_units": deltas,
                        "all_inactive_groups": sorted(
                            set(self.description.groups) - {group}
                        ),
                        "reason": "caller checks complete body before refreshing source timestamp",
                    },
                )
                if any(
                    deltas[name]
                    > (0.0 if spec.unit == "count" else self.tolerance.stop_joint_rad)
                    for spec in self.description.groups.values()
                    for name in spec.joint_names
                ):
                    raise AcceptanceFailure(
                        "Actual full body changed during cuRobo planning; refusing to rebase"
                    )
                trajectory = replace(
                    result.trajectory,
                    start_time_ns=fresh.source_time_ns,
                    clock_id=fresh.clock_id,
                )
                if (
                    trajectory.environment_version != environment.version
                    or trajectory.full_start_positions != state.positions
                ):
                    raise AcceptanceFailure(
                        "cuRobo trajectory lost its checked environment/full inactive start"
                    )
                self.evidence.record("submitted_curobo_trajectory", trajectory)
                before = self.oracle.native.latest()
                handle = self.robot.submit_trajectory(trajectory)
                self.evidence.record(
                    "curobo_command_accepted",
                    {"command_id": handle.command_id, "status": handle.status},
                )
                executed = handle.wait(timeout_s=trajectory.timeout_s + 2)
                self.evidence.record("curobo_native_execution", executed)
                if executed.status != CommandStatus.SUCCEEDED:
                    raise AcceptanceFailure(
                        "Native cuRobo trajectory execution failed: " + str(executed)
                    )
                self.check_raw_native_path(
                    planner,
                    state,
                    environment,
                    self.oracle.native.since(before["sequence"]),
                    "curobo-" + group,
                )
                reached = self.snapshot("curobo-reached-" + group)
                residual = pose_error(
                    self.oracle.relative_pose(reached, self.model.tcp_frames[group]),
                    request.target_pose,
                )
                self.evidence.record(
                    "curobo_native_endpoint",
                    {
                        "translation_error_m": residual[0],
                        "rotation_error_rad": residual[1],
                        "tolerance_m": self.tolerance.ik_translation_m,
                        "tolerance_rad": self.tolerance.ik_rotation_rad,
                    },
                )
                if (
                    residual[0] > self.tolerance.ik_translation_m
                    or residual[1] > self.tolerance.ik_rotation_rad
                ):
                    raise AcceptanceFailure(
                        "Actual native cuRobo endpoint missed its measured native target"
                    )

    def collision_detour(self):
        """Measure a reachable segment, block its baseline, execute an OMPL detour."""
        from dataclasses import replace
        from lia_robots.models.computation import JointConfiguration, Pose
        from lia_robots.planning.types import (
            BoxObstacle,
            EnvironmentSnapshot,
            PlanRequest,
        )
        from lia_robots.core.types import CommandStatus

        with self.case("collision_obstacle_detour"), self.preserve_verifier():
            group = "left_arm"
            frame = self.model.tcp_frames[group]
            for control_group in self.description.groups:
                self.submit_positions(
                    control_group,
                    self.configuration(self.snapshots[0], rounded=True).positions,
                )
            start_native = self.snapshot("detour-native-start")
            start = self.configuration(start_native, rounded=True)
            target_positions = dict(start.positions)
            first = self.description.groups[group].joint_names[0]
            limit = next(
                joint for joint in self.description.joints if joint.name == first
            )
            target_positions[first] += (
                0.5 if target_positions[first] + 0.5 <= limit.upper else -0.5
            )
            self.submit_positions(group, target_positions, duration_s=3.0)
            goal_native = self.snapshot("detour-native-goal")
            goal = self.configuration(goal_native, rounded=True)
            self.submit_positions(group, start.positions, duration_s=3.0)
            returned_native = self.snapshot("detour-returned-start")
            returned = self.configuration(returned_native, rounded=True)
            differences = {
                name: abs(returned.positions[name] - start.positions[name])
                for name in self.description.groups[group].joint_names
            }
            if max(differences.values()) > self.tolerance.stop_joint_rad:
                raise AcceptanceFailure(
                    "Native arm did not return to the declared detour start"
                )
            start = returned
            observed = self.robot.observe()
            free = EnvironmentSnapshot(
                "native-detour",
                _sha(start_native["artifact"]),
                self.model.root_frame,
                Pose(**start_native["world_from_root"]),
                (),
            )
            request = PlanRequest(
                start,
                group,
                frame,
                Pose(**self.oracle.relative_pose(goal_native, frame)),
                self.model.root_frame,
                free,
                observed.source_time_ns,
                observed.clock_id,
                planning_time_s=20.0,
                translation_tolerance_m=self.tolerance.ik_translation_m,
                rotation_tolerance_rad=self.tolerance.ik_rotation_rad,
            )
            # Ensure the actual backend exists, using the measured native target.
            unobstructed = self.robot.plan(request)
            self.evidence.record("detour_unobstructed_plan", unobstructed)
            if not unobstructed.success:
                raise AcceptanceFailure(
                    f"Measured native detour goal is not collision reachable: {unobstructed.message}"
                )
            planner = self.collision_verifier()
            baseline_positions = dict(start.positions)
            for name in self.description.groups[group].joint_names:
                baseline_positions[name] = (
                    start.positions[name] + goal.positions[name]
                ) / 2
            baseline = JointConfiguration(
                baseline_positions,
                start.units,
                start.model_version,
                start.calibration_version,
            )
            source, _, _, _ = _urdf(self.oracle.source_urdf)
            collisions = {
                link.get("name"): link.find("collision")
                for link in source.findall("link")
                if link.find("collision") is not None
            }
            chain, cursor = [], frame
            while cursor in self.oracle.parents:
                if cursor in collisions:
                    chain.append(cursor)
                cursor = self.oracle.parents[cursor][0]
            selected = None
            # Candidates are geometry-frame points carried by independently
            # measured body poses. The real full-body FCL service must establish
            # the free endpoints and colliding baseline before a box is accepted.
            for link in chain[:4]:
                origin = _origin(collisions[link].find("origin"))
                for local in (
                    (0.0, 0.0, 0.0),
                    (0.0, 0.0, 0.05),
                    (0.0, 0.0, 0.1),
                    (0.05, 0.0, 0.0),
                    (0.0, 0.05, 0.0),
                ):
                    point = origin @ np.array([*local, 1.0])
                    a = (
                        pose_matrix(start_native["world_from_source_links"][link])
                        @ point
                    )
                    b = (
                        pose_matrix(goal_native["world_from_source_links"][link])
                        @ point
                    )
                    center = tuple(float(value) for value in ((a + b) / 2)[:3])
                    if np.linalg.norm(a[:3] - b[:3]) < 0.06:
                        continue
                    obstacle = BoxObstacle(
                        "native_segment_obstacle",
                        (0.012, 0.012, 0.012),
                        Pose(center, (0.0, 0.0, 0.0, 1.0)),
                    )
                    environment = replace(
                        free,
                        version=free.version
                        + "-"
                        + hashlib.sha256(json.dumps(center).encode()).hexdigest()[:12],
                        obstacles=(obstacle,),
                    )
                    checks = {
                        "start": planner.check_state(start, environment),
                        "goal": planner.check_state(goal, environment),
                        "baseline": planner.check_state(baseline, environment),
                    }
                    self.evidence.record(
                        "native_obstacle_candidate",
                        {
                            "source_collision_link": link,
                            "local_geometry_point_m": local,
                            "native_start_point_world_m": a[:3],
                            "native_goal_point_world_m": b[:3],
                            "environment": environment,
                            "checks": checks,
                        },
                    )
                    if (
                        checks["start"].valid
                        and checks["goal"].valid
                        and not checks["baseline"].valid
                        and any(
                            "native_segment_obstacle" in contact
                            for contact in checks["baseline"].contacts
                        )
                    ):
                        selected = environment
                        break
                if selected is not None:
                    break
            if selected is None:
                raise AcceptanceFailure(
                    "No measured native obstacle candidate gave clear endpoints and a colliding baseline"
                )
            request = replace(request, environment=selected)
            self.evidence.record("detour_request", request)
            result = self.robot.plan(request)
            self.evidence.record("detour_calculation", result)
            if (
                not result.success
                or result.trajectory is None
                or not result.path_checks
                or any(not check.valid for check in result.path_checks)
            ):
                raise AcceptanceFailure(
                    f"Actual OMPL failed to route around the measured obstacle: {result.message}"
                )
            # A valid returned path when the full-state straight baseline was
            # measured colliding establishes an actual detour. Retain its points
            # and all backend collision checks, then measure actual execution.
            fresh = self.robot.observe()
            if any(
                abs(fresh.positions[name] - start.positions[name])
                > self.tolerance.stop_joint_rad
                for name in self.description.groups[group].joint_names
            ):
                raise AcceptanceFailure("Native detour start changed while planning")
            trajectory = replace(
                result.trajectory,
                start_time_ns=fresh.source_time_ns,
                clock_id=fresh.clock_id,
            )
            self.evidence.record("submitted_detour_trajectory", trajectory)
            before = self.oracle.native.latest()
            handle = self.robot.submit_trajectory(trajectory)
            executed = handle.wait(timeout_s=trajectory.timeout_s + 2)
            self.evidence.record("native_detour_execution", executed)
            if executed.status != CommandStatus.SUCCEEDED:
                raise AcceptanceFailure(f"Native detour execution failed: {executed}")
            # Independently check raw native states against the same explicit
            # full-body collision scene, rather than only checking planned q.
            measurements = self.oracle.native.since(before["sequence"])
            self.check_raw_native_path(
                planner, start, selected, measurements, "moveit-detour"
            )
            reached = self.snapshot("detour-native-reached")
            residual = pose_error(
                self.oracle.relative_pose(reached, frame), request.target_pose
            )
            self.evidence.record(
                "native_detour_endpoint",
                {
                    "translation_error_m": residual[0],
                    "rotation_error_rad": residual[1],
                    "tolerance_m": self.tolerance.ik_translation_m,
                    "tolerance_rad": self.tolerance.ik_rotation_rad,
                },
            )
            if (
                residual[0] > self.tolerance.ik_translation_m
                or residual[1] > self.tolerance.ik_rotation_rad
            ):
                raise AcceptanceFailure(
                    "Executed detour missed the measured native target"
                )

    def submit_daemon_trajectory(self, body, trajectory):
        self.evidence.record("submitted_trajectory", trajectory)
        before = self.oracle.native.latest()
        self.evidence.record("native_before_trajectory_submit", before)
        return before, body.submit_trajectory(trajectory)

    def hold_daemon_hands(self):
        """Hold explicit public targets rather than an unrepresentable half count."""
        groups = ("left_hand", "right_hand")
        if not set(groups) <= self.description.groups.keys():
            raise AcceptanceFailure(
                "Daemon hand setup requires both independent hand groups"
            )
        observed = self.robot.observe()
        targets = {
            group: {
                name: observed.positions[name]
                for name in self.description.groups[group].joint_names
            }
            for group in groups
        }
        self.evidence.record(
            "daemon_hand_hold_targets",
            {
                "targets": targets,
                "source_time_ns": observed.source_time_ns,
                "reason": "explicit named hand holds before timed arm lifecycle tests; no start-guard relaxation",
            },
        )
        for group in groups:
            self.submit_positions(group, targets[group])
        measured = self.snapshot("daemon-held-hands")
        public, half_steps = public_state_from_native(
            self.description,
            self.protocol,
            measured["native_joint_sample"]["positions"],
        )
        errors, margins = {}, {}
        for group in groups:
            spec = self.description.groups[group]
            if spec.unit not in ("rad", "count"):
                raise AcceptanceFailure(
                    "Daemon hand setup requires declared rad or count units"
                )
            for name, target in targets[group].items():
                if not math.isfinite(public[name]):
                    raise AcceptanceFailure(
                        "Daemon held hand has nonfinite native feedback"
                    )
                errors[name] = abs(public[name] - target)
                if spec.unit == "count":
                    # q=0 can be exactly 127.5 counts. An unchanged rounded 128
                    # alone does not prove an actual hold away from that edge.
                    margin = (
                        (0.5 - errors[name])
                        * 2
                        * half_steps[self.model.public_joint_map[name]]
                    )
                    margins[name] = margin
                    if margin <= self.tolerance.native_limit_rad:
                        raise AcceptanceFailure(
                            "Native held count state remains at or outside its quantization bin"
                        )
                elif errors[name] > self.tolerance.native_joint_rad:
                    raise AcceptanceFailure(
                        "Native hand missed its explicit held target"
                    )
        self.evidence.record(
            "native_daemon_hand_hold",
            {
                "targets": targets,
                "native_snapshot_artifact": measured["artifact"],
                "errors_in_public_units": errors,
                "count_bin_margin_rad": margins,
                "native_float_margin_rad": self.tolerance.native_limit_rad,
                "rad_tolerance": self.tolerance.native_joint_rad,
            },
        )

    def daemon(self, seed, *, inspect=True):
        from contextlib import ExitStack
        from lia_robots.daemon.client import ClientConfig, RobotClient
        from lia_robots.daemon import DaemonConfig, RobotDaemon
        from lia_robots.models.computation import FKRequest
        from lia_robots.core.types import (
            CommandStatus,
            TimedTrajectory,
            TrajectoryPoint,
        )

        native_robot = self.robot
        native_robot.close()
        try:
            with RobotDaemon(
                native_robot,
                DaemonConfig(endpoint="tcp://127.0.0.1:0", heartbeat_timeout_s=3.0),
            ) as service:

                def client(control=False):
                    return RobotClient(
                        ClientConfig(
                            endpoint=service.endpoint,
                            robot_id=self.description.robot_id,
                            robot_type=self.description.robot_type,
                            control=control,
                            heartbeat_interval_s=0.25,
                            request_timeout_s=10.0,
                        )
                    )

                with ExitStack() as stack:
                    reader_a = stack.enter_context(client())
                    reader_b = stack.enter_context(client())
                    controller = stack.enter_context(client(True))
                    self.robot = controller
                    with self.case("daemon_readers_exclusive_parity"):
                        if (
                            reader_a.describe() != native_robot.describe()
                            or reader_b.describe() != native_robot.describe()
                        ):
                            raise AcceptanceFailure("Native/daemon descriptions differ")
                        self.evidence.record(
                            "exclusive_control_rejection",
                            require_control_refusal(client(True)),
                        )
                        from .robots import robot_class

                        local_contender = robot_class(self.description.robot_type)(
                            native_robot.config
                        )
                        self.evidence.record(
                            "in_process_device_lease_rejection",
                            require_control_refusal(
                                local_contender,
                                device_identities=native_robot._device_identities(),
                            ),
                        )
                        streams = [
                            stream.name
                            for stream in self.description.streams
                            if not stream.name.startswith("camera.")
                        ]
                        if not streams:
                            raise AcceptanceFailure(
                                "No joint stream for multiple-reader acceptance"
                            )
                        subscriptions = [
                            stack.enter_context(
                                reader.subscribe_stream(streams[0], capacity=4)
                            )
                            for reader in (reader_a, reader_b)
                        ]
                        for index, subscription in enumerate(subscriptions):
                            first = subscription.read(timeout_s=5.0)
                            second = subscription.read(timeout_s=5.0)
                            self.evidence.record(
                                "reader_stream",
                                {
                                    "reader": index,
                                    "first": first,
                                    "second": second,
                                    "dropped_samples": subscription.dropped_samples,
                                },
                            )
                            if second.source_time_ns <= first.source_time_ns:
                                raise AcceptanceFailure(
                                    "Daemon stream did not preserve source pacing/order"
                                )
                        measured = self.snapshot("daemon-parity")
                        state = self.configuration(measured, rounded=True)
                        request = FKRequest(
                            state, tuple(self.oracle.links), self.model.root_frame
                        )
                        local, remote = native_robot.fk(request), controller.fk(request)
                        errors = {
                            name: pose_error(local.poses[name], remote.poses[name])
                            for name in self.oracle.links
                        }
                        self.evidence.record("native_daemon_fk_parity", errors)
                        if any(a > 1e-12 or b > 1e-12 for a, b in errors.values()):
                            raise AcceptanceFailure(
                                "Daemon changed typed offline FK results"
                            )

                    with self.case("daemon_hand_hold_setup"):
                        self.hold_daemon_hands()

                    def live_trajectory(body):
                        measured = body.observe()
                        group = "left_arm"
                        names = self.description.groups[group].joint_names
                        joint = next(
                            item
                            for item in self.description.joints
                            if item.name == names[0]
                        )
                        end = dict(measured.positions)
                        end[names[0]] += (
                            0.25 if end[names[0]] + 0.25 <= joint.upper else -0.25
                        )
                        return TimedTrajectory(
                            group=group,
                            joint_names=names,
                            points=(
                                TrajectoryPoint(
                                    4.0, tuple(end[name] for name in names)
                                ),
                            ),
                            unit="rad",
                            start_positions={
                                name: measured.positions[name] for name in names
                            },
                            full_start_positions=dict(measured.positions),
                            start_time_ns=measured.source_time_ns,
                            clock_id=measured.clock_id,
                            model_version=self.description.model_ref.version,
                            calibration_version=self.description.calibration_version,
                            timeout_s=20.0,
                        )

                    with self.case("daemon_reader_close_continuity"):
                        trajectory = live_trajectory(controller)
                        before, handle = self.submit_daemon_trajectory(
                            controller, trajectory
                        )
                        self.wait_partial_motion(before, trajectory.group, handle)
                        reader_a.close()
                        result = handle.wait(timeout_s=22.0)
                        self.evidence.record("controller_after_reader_close", result)
                        if result.status != CommandStatus.SUCCEEDED:
                            raise AcceptanceFailure(
                                "Closing a read-only client stopped another client's command"
                            )
                        reader_b.observe()

                    with self.case("daemon_controller_close_reconnect"):
                        trajectory = live_trajectory(controller)
                        before, handle = self.submit_daemon_trajectory(
                            controller, trajectory
                        )
                        self.wait_partial_motion(before, trajectory.group, handle)
                        controller.close()
                        self.stationary("left_arm", "daemon controller close")
                        replacement = stack.enter_context(client(True))
                        self.robot = replacement
                        self.submit_positions(
                            "left_arm", replacement.observe().positions
                        )
                        reader_b.observe()
                        self.evidence.record(
                            "reconnect_after_client_close",
                            {
                                "endpoint": service.endpoint,
                                "robot_id": replacement.describe().robot_id,
                                "reader_continues": True,
                            },
                        )
                        replacement.close()

                    with self.case("daemon_process_loss_reconnect"):
                        observation = reader_b.observe()
                        # Child builds its trajectory from its own fresh source
                        # observation, rather than passing an already stale start.
                        payload = {
                            "endpoint": service.endpoint,
                            "robot_id": self.description.robot_id,
                            "robot_type": self.description.robot_type,
                        }
                        loss_path = self.evidence.output / "loss-client.stderr"
                        with loss_path.open("w") as child_error:
                            child = subprocess.Popen(
                                [sys.executable, "-c", _LOSS_CLIENT],
                                stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,
                                stderr=child_error,
                                text=True,
                            )
                            try:
                                child.stdin.write(json.dumps(payload) + "\n")
                                child.stdin.flush()
                                child.stdin.close()
                                import select

                                if not select.select([child.stdout], [], [], 15)[0]:
                                    raise AcceptanceFailure(
                                        "Owned loss-test client failed to submit within wall deadline"
                                    )
                                response = child.stdout.readline()
                                if not response:
                                    raise AcceptanceFailure(
                                        f"Owned loss-test client failed: {loss_path.read_text()}"
                                    )
                                ack = json.loads(response)
                                self.evidence.record("loss_client_submit", ack)
                                before = self.oracle.native.latest()
                                owned_handle = native_robot._active
                                if (
                                    owned_handle is None
                                    or owned_handle.command_id != ack["command_id"]
                                ):
                                    raise AcceptanceFailure(
                                        "Owned loss-test client command is no longer active"
                                    )
                                moved = self.wait_partial_motion(
                                    before, "left_arm", owned_handle
                                )
                                joint = self.description.groups["left_arm"].joint_names[
                                    0
                                ]
                                if (
                                    abs(
                                        moved["positions"][joint]
                                        - before["positions"][joint]
                                    )
                                    < self.tolerance.partial_motion_rad
                                ):
                                    raise AcceptanceFailure(
                                        "Client loss test did not reach partial native motion"
                                    )
                                child.kill()  # Only the subprocess created by this check.
                                exit_code = child.wait(timeout=5)
                                self.evidence.record(
                                    "owned_client_process_loss",
                                    {
                                        "pid": child.pid,
                                        "exit_code": exit_code,
                                        "stderr_artifact": loss_path.resolve(),
                                        "native_partial_delta_rad": moved["positions"][
                                            joint
                                        ]
                                        - before["positions"][joint],
                                    },
                                )
                            finally:
                                if child.poll() is None:
                                    child.kill()
                                    child.wait(timeout=5)
                                child.stdout.close()
                        deadline = time.monotonic() + 12
                        recovered = None
                        refusals = []
                        while time.monotonic() < deadline:
                            attempt = client(True)
                            try:
                                attempt.__enter__()
                                recovered = stack.enter_context(attempt)
                                break
                            except PermissionError as error:
                                if not is_exclusive_ownership_refusal(error):
                                    raise
                                refusals.append(
                                    {
                                        "type": type(error).__name__,
                                        "error": str(error),
                                        "remaining_wall_s": max(
                                            0.0, deadline - time.monotonic()
                                        ),
                                    }
                                )
                                attempt.close()
                                sequence = self.oracle.native.latest()["sequence"]
                                self.oracle.native.latest(
                                    after_sequence=sequence, timeout_s=2
                                )
                        self.evidence.record(
                            "reconnect_retained_ownership",
                            {
                                "refusals": refusals,
                                "wall_deadline_s": 12.0,
                                "scope": "retry only typed ownership denial while native stop is pending",
                            },
                        )
                        if recovered is None:
                            raise AcceptanceFailure(
                                "Daemon failed to release lost control session within wall deadline"
                            )
                        self.robot = recovered
                        self.stationary("left_arm", "daemon client process loss")
                        reader_b.observe()
                        self.submit_positions("left_arm", recovered.observe().positions)
                        self.evidence.record(
                            "service_continuity_after_loss",
                            {
                                "endpoint": service.endpoint,
                                "reader_source_time_ns": reader_b.observe().source_time_ns,
                                "following_command_succeeded": True,
                            },
                        )
                        recovered.close()

                    if inspect:
                        with self.case("inspect_daemon"):
                            remote_body = client(True)
                            self.robot = remote_body
                            self.inspect_eval(
                                remote_body,
                                self.evidence.output / "inspect-daemon",
                                seed,
                                mode="daemon",
                            )
                            reader_b.observe()
        finally:
            self.robot = native_robot


_LOSS_CLIENT = r"""
import json, sys, threading
from lia_robots.daemon.client import ClientConfig, RobotClient
from lia_robots.core.types import TimedTrajectory, TrajectoryPoint
args = json.loads(sys.stdin.readline())
with RobotClient(ClientConfig(**args, control=True, heartbeat_interval_s=.25,
                              request_timeout_s=10.)) as body:
    measured = body.observe()
    description = body.describe()
    names = description.groups['left_arm'].joint_names
    spec = next(j for j in description.joints if j.name == names[0])
    values = dict(measured.positions)
    values[names[0]] += .25 if values[names[0]]+.25 <= spec.upper else -.25
    trajectory = TimedTrajectory('left_arm', names,
        (TrajectoryPoint(4., tuple(values[n] for n in names)),), 'rad',
        {n: measured.positions[n] for n in names}, measured.source_time_ns,
        measured.clock_id, model_version=description.model_ref.version,
        calibration_version=description.calibration_version,
        full_start_positions=dict(measured.positions), timeout_s=20.)
    handle = body.submit_trajectory(trajectory)
    print(json.dumps({'command_id': handle.command_id, 'status': handle.status,
                      'source_time_ns': measured.source_time_ns}), flush=True)
    threading.Event().wait(30.)
"""


def validate(
    config_file,
    sim_output,
    output,
    *,
    seed=42,
    cameras=True,
    inspect=True,
    probe=False,
    daemon_only=False,
    collision=False,
    detour=False,
    curobo=False,
):
    selection = acceptance_selection(
        probe=probe,
        daemon_only=daemon_only,
        cameras=cameras,
        inspect=inspect,
        collision=collision,
        detour=detour,
        curobo=curobo,
    )
    import yaml
    from lia_robots import load_robot_config
    from .control import SceneControl
    from .robots import load_device_protocol, load_robot_model, robot_class

    config_file, sim_output, output = Path(config_file), Path(sim_output), Path(output)
    if (output / "acceptance.json").exists() or (
        output / "native-joints.jsonl"
    ).exists():
        raise ValueError(
            "Acceptance output already contains evidence; choose a fresh run directory"
        )
    robot_type = yaml.safe_load(config_file.read_text())["name"]
    if robot_type not in ("franka_lsharpa_rg20", "franka_sharpa", "franka_wuji"):
        raise ValueError(
            "Native acceptance requires an existing fixed dual-Franka assembly"
        )
    config = load_robot_config(robot_type, config_file=config_file)
    if not cameras:
        config = load_robot_config(
            robot_type,
            config_file=config_file,
            overrides=[
                f"cameras.{name}.enabled=false" for name in vars(config.cameras)
            ],
        )
    if not config.connection.use_sim_time:
        raise ValueError(
            "Native acceptance requires a simulated instance with use_sim_time"
        )
    robot = robot_class(robot_type)(
        config, planning_output=output / "backends" / "actual"
    )
    model = load_robot_model(robot_type)
    protocol = load_device_protocol(robot_type, model)
    frame_path = sim_output / "robots" / config.robot_id / "native-frames.json"
    frames = json.loads(frame_path.read_text())
    tolerance = Tolerances()
    evidence = Evidence(
        output,
        acceptance_manifest(config_file, sim_output, robot.describe(), frames),
        tolerance,
    )
    evidence.report.update(selection)
    evidence.flush()
    runner = native = None
    try:
        with (
            SceneControl(timeout_s=30) as control,
            NativeFeedback(output / "native-joints.jsonl") as native,
        ):
            oracle = FrozenOracle(control, native, frames, model["robot_path"], output)
            robot.__enter__()
            runner = AcceptanceRun(robot, protocol, oracle, evidence, tolerance)
            if probe:
                with runner.case("native_probe"):
                    snapshot = runner.snapshot("probe", settled=False)
                    angles, derived = oracle.native_angles(snapshot)
                    evidence.record(
                        "native_measured_joint_angles",
                        {"raw_and_mimic_rad": angles, "relative_body_rad": derived},
                    )
            elif daemon_only:
                if cameras:
                    runner.cameras()
                runner.daemon(seed, inspect=inspect)
            else:
                if cameras:
                    runner.cameras()
                runner.configurations()
                runner.negative_computation()
                runner.negative_submission()
                runner.ik()
                runner.moving_reference_ik()
                runner.trajectories()
                runner.reset_pause(seed)
                if collision:
                    runner.collision_planning()
                if detour:
                    runner.collision_detour()
                if curobo:
                    runner.curobo_planning()
                if inspect:
                    with runner.case("inspect_native"):
                        runner.inspect_eval(
                            robot, output / "inspect-native", seed, mode="native"
                        )
                runner.daemon(seed, inspect=inspect)
            with runner.case("clean_close"):
                try:
                    robot.close()
                finally:
                    runner.close()
                evidence.record(
                    "native_connection_closed", {"robot_id": config.robot_id}
                )
    except BaseException as error:
        evidence.report.update(
            status="failed",
            error=str(error),
            error_type=type(error).__name__,
            traceback=traceback.format_exc(),
        )
        evidence.flush()
        raise
    finally:
        try:
            robot.close()
        finally:
            try:
                if runner is not None:
                    runner.close()
            finally:
                artifacts = output / "backends" / "actual"
                evidence.report["planner_artifacts"] = {
                    "directory": str(artifacts.resolve()),
                    "sha256": {
                        str(path.relative_to(artifacts)): _sha(path)
                        for path in artifacts.rglob("*")
                        if path.is_file()
                    },
                }
                if native is not None:
                    evidence.report["native_samples"] = native.count
                    evidence.report["native_sample_journal"] = native.journal_evidence()
                evidence.flush()
    return evidence.finish(runner.required)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument(
        "--sim-output",
        type=Path,
        required=True,
        help="Running simulator output containing runtime.json and native-frames.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Fresh directory for durable native evidence",
    )
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--probe",
        action="store_true",
        help="Only measure frozen raw native pose/joint evidence",
    )
    mode.add_argument(
        "--daemon-only",
        action="store_true",
        help="Separate scoped native daemon lifecycle/client Inspect diagnostic",
    )
    parser.add_argument(
        "--no-cameras",
        action="store_true",
        help="Explicitly scoped helper run; full gate requires RGB",
    )
    parser.add_argument(
        "--no-inspect",
        action="store_true",
        help="Explicitly scoped helper run; full gate requires Inspect",
    )
    parser.add_argument(
        "--collision",
        action="store_true",
        help="Also exercise coordinator's actual collision planner",
    )
    parser.add_argument(
        "--detour",
        action="store_true",
        help="Also prove/execute a collision obstacle detour (implies --collision)",
    )
    parser.add_argument(
        "--curobo",
        action="store_true",
        help="Also execute actual cuRobo plans on both arms with raw native FCL checks",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if args.daemon_only and (args.collision or args.detour or args.curobo):
        parser.error("--daemon-only excludes collision/planner checks")
    try:
        report = validate(
            args.robot_config,
            args.sim_output,
            args.output,
            seed=args.seed,
            cameras=not args.no_cameras,
            inspect=not args.no_inspect,
            probe=args.probe,
            daemon_only=args.daemon_only,
            collision=args.collision or args.detour,
            detour=args.detour,
            curobo=args.curobo,
        )
        print(
            f"{report['status'].upper()}: {args.output.resolve() / 'acceptance.json'}",
            flush=True,
        )
        return 0 if report["status"] == "passed" else 1
    except Exception as error:
        traceback.print_exc()
        if not (args.output / "acceptance.json").exists():
            _write(
                args.output / "acceptance.json",
                {
                    "status": "failed",
                    "error": str(error),
                    "error_type": type(error).__name__,
                    "traceback": traceback.format_exc(),
                    **acceptance_selection(
                        probe=args.probe,
                        daemon_only=args.daemon_only,
                        cameras=not args.no_cameras,
                        inspect=not args.no_inspect,
                        collision=args.collision or args.detour,
                        detour=args.detour,
                        curobo=args.curobo,
                    ),
                    "argv": sys.argv,
                    "packages": _versions(),
                    "tolerances": asdict(Tolerances()),
                    "robot_config": args.robot_config.resolve(),
                    "sim_output": args.sim_output.resolve(),
                },
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

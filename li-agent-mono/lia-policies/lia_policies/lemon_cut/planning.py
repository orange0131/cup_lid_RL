"""Task geometry and joint constraints, independent of planning backends."""

import numpy as np
from scipy.spatial.transform import Rotation


def resolve_targets(config, center, center_frame, lookup):
    """Resolve all approach/grasp/lift poses with transforms from one capture time."""

    def transform(output, source):
        return (
            np.eye(4)
            if output == source
            else np.asarray(lookup(output, source), dtype=float)
        )

    def offset(pose, output, offsets):
        result = pose.copy()
        for item in offsets:
            result[:3, 3] += transform(output, item["frame"])[:3, :3] @ item["xyz"]
        return result

    def pose(target, output, *, detected=False):
        spec = target["pose"]
        position_frame = transform(output, spec["frame"])
        orientation_frame = transform(
            output, spec.get("orientation_frame", spec["frame"])
        )
        result = np.eye(4)
        result[:3, :3] = (
            orientation_frame[:3, :3]
            @ Rotation.from_quat(spec["orientation_xyzw"]).as_matrix()
        )
        result[:3, 3] = position_frame[:3, :3] @ spec["xyz"]
        result[:3, 3] += (
            (transform(output, center_frame) @ np.r_[center, 1.0])[:3]
            if detected
            else position_frame[:3, 3]
        )
        return offset(result, output, target.get("offsets", ()))

    targets = {}
    for name in ("lemon", "knife"):
        section = config[name]
        output = section["output_frame"]
        grasp = pose(section["grasp_target"], output, detected=name == "lemon")
        targets[name + "_grasp"] = grasp
        for stage in ("pregrasp", "lift"):
            targets[name + "_" + stage] = offset(
                grasp, output, section[stage + "_target"].get("offsets", ())
            )
    knife = config["knife"]
    targets["knife_above"] = pose(
        knife["approach_waypoints"][0]["target"], knife["output_frame"]
    )
    return targets


def motion_target(data, joint_limits, positions, stage, targets):
    config = data.config
    linear = stage in ("lemon_grasp", "lemon_lift", "knife_grasp", "knife_lift")
    alignment = stage in ("cut_alignment", "post_push_cut_alignment")
    left = stage.startswith("lemon_")
    section = config["lemon" if left else "knife"]
    profiles = config["planning"]["profiles"]
    profile_name = (
        config["execution"]["start_alignment_constraint_profile"]
        if alignment
        else section["motion_profile"]
    )
    profile = profiles[profile_name]
    groups = (
        ("left_arm", "right_arm")
        if alignment
        else ("left_arm",)
        if left
        else ("right_arm",)
    )
    active = tuple(
        joint for group in groups for joint in profiles[group]["joint_names"]
    )
    if active != tuple(profile["joint_names"]):
        raise ValueError("profile joints do not match the selected motion stage")
    arms = data.trajectory.joint_names
    margin = profile["joint_limit_margin"]
    limits = {
        name: (joint_limits[name][0] + margin, joint_limits[name][1] - margin)
        for name in arms
    }
    if any(not low <= positions[name] <= high for name, (low, high) in limits.items()):
        raise ValueError("measured arm start violates inward model margin")
    bounds = {name: limits[name] for name in active}
    if stage in ("lemon_pregrasp", "lemon_place"):
        key = (
            "pick_joint_path_constraints"
            if stage == "lemon_pregrasp"
            else "place_joint_path_constraints"
        )
        for item in section[key]:
            if item["reference"] != "start_state":
                raise ValueError(
                    "joint path constraints require measured-start-relative reference"
                )
            name = item["joint_name"]
            center = positions[name] + item["position"]
            low, high = bounds[name]
            bounds[name] = (
                max(low, center - item["tolerance_below"]),
                min(high, center + item["tolerance_above"]),
            )
    goal, pose, seed = {}, None, None
    if stage == "lemon_place":
        goal = dict(zip(active, section["place_qpos"], strict=True))
    elif alignment or stage == "knife_place":
        recording = (
            data.post_push_trajectory
            if stage == "post_push_cut_alignment"
            else data.trajectory
        )
        first = dict(
            zip(recording.joint_names, recording.points[0].positions, strict=True)
        )
        goal = {name: first[name] for name in active}
    else:
        pose = targets[stage]
        target = (
            section["approach_waypoints"][0]["target"]
            if stage == "knife_above"
            else section[stage.split("_", 1)[1] + "_target"]
        )
        if not linear and "ik_seed_qpos" in target:
            seed = dict(zip(active, target["ik_seed_qpos"], strict=True))
    return dict(
        chains=groups,
        profile=profile,
        goal=goal if pose is None else pose,
        reference_frame=section["output_frame"] if pose is not None else None,
        joint_bounds=bounds,
        seed=seed,
        linear=linear,
    )

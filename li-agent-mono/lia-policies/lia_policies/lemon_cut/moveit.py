"""Lemon-cut with OMPL approaches and Pilz Cartesian grasp/lift motions."""

import math

from .planning import motion_target
from .policy import LemonCutPolicy


def motion_request(data, joint_limits, positions, velocities, stage, targets):
    if data.config["planning"]["pipeline_id"] != "ompl":
        raise ValueError("task requests require the configured OMPL/Pilz pipelines")
    target = motion_target(data, joint_limits, positions, stage, targets)
    profile, linear = target["profile"], target["linear"]
    arms = data.trajectory.joint_names
    if linear and (
        any(
            name not in velocities or not math.isfinite(velocities[name])
            for name in arms
        )
        or max(abs(velocities[name]) for name in arms)
        > profile["linear_start_velocity_tolerance"]
    ):
        raise ValueError("LIN requires measured stationary arms")
    return dict(
        start=dict(positions),
        group=profile["planning_group"],
        goal=target["goal"],
        target_frame=profile.get("end_effector_link"),
        reference_frame=target["reference_frame"],
        joint_bounds=target["joint_bounds"],
        seed=target["seed"],
        pipeline=profile["cartesian_line_pipeline_id"]
        if linear
        else profile["pipeline_id"],
        planner=profile["cartesian_line_planner_id"]
        if linear
        else profile["planner_id"],
        planning_time_s=profile["allowed_planning_time"],
        attempts=profile["num_planning_attempts"],
        velocity_scale=profile["max_velocity_scaling"],
        acceleration_scale=profile["max_acceleration_scaling"],
        joint_tolerance=profile["joint_tolerance"],
        position_tolerance_m=profile.get("position_tolerance", 0.005),
        orientation_tolerance_rad=profile.get("orientation_tolerance", 0.05),
        ik_timeout_s=profile.get("ik_timeout_sec", 0.1),
    )


class MoveItLemonCutPolicy(LemonCutPolicy):
    def _trajectory_for(self, stage, targets):
        model = self.motion.model
        positions = model.state(dict(zip(self.names, self._measured)))
        velocities = {
            urdf: self._velocity[self._indices[public]]
            for chain in model.chains
            for public, urdf in zip(chain.joints, chain.urdf_joints, strict=True)
        }
        request = motion_request(
            self.data, self.motion.joint_limits, positions, velocities, stage, targets
        )
        return self.motion.plan(**request)

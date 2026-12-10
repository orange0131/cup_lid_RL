"""Standard MoveIt services; the supplied ROS runtime owns clients and its executor."""

from __future__ import annotations

import hashlib
import threading
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from collections.abc import Mapping

from ..core.kinematics import IKError
from ..core.motion import PlanningError, Trajectory
from ._model import RobotModel, reaches, transform


class MoveIt:
    def __init__(
        self,
        model,
        ros,
        *,
        namespace="",
        move_group=None,
        timeout_s=10.0,
        start_state_tolerance=0.0,
    ):
        from moveit_msgs.srv import GetMotionPlan, GetPositionFK, GetPositionIK
        from rcl_interfaces.srv import GetParameters

        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self.model, self.timeout_s = model, timeout_s
        self._model = RobotModel(model, start_state_tolerance=start_state_tolerance)
        (self._root,) = set(self._model.links) - {
            joint.find("child").get("link") for joint in self._model.joints.values()
        }
        prefix = "/" + namespace.strip("/") if namespace.strip("/") else ""
        self._parameters = ros.node.create_client(
            GetParameters, (move_group or prefix + "/move_group") + "/get_parameters"
        )
        self._fk = ros.node.create_client(GetPositionFK, prefix + "/compute_fk")
        self._ik = ros.node.create_client(GetPositionIK, prefix + "/compute_ik")
        self._plan = ros.node.create_client(
            GetMotionPlan, prefix + "/plan_kinematic_path"
        )
        self._check_model()

    def _call(self, client, request):
        import time

        deadline = time.monotonic() + self.timeout_s
        if not client.wait_for_service(timeout_sec=self.timeout_s):
            raise TimeoutError(f"MoveIt service unavailable: {client.srv_name}")
        done = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _: done.set())
        if not done.wait(max(0.0, deadline - time.monotonic())):
            client.remove_pending_request(future)
            future.cancel()
            raise TimeoutError(f"MoveIt service timed out: {client.srv_name}")
        return future.result()

    def _check_model(self):
        from rcl_interfaces.srv import GetParameters

        values = self._call(
            self._parameters,
            GetParameters.Request(
                names=["robot_description", "robot_description_semantic"]
            ),
        ).values
        if (
            len(values) != 2
            or any(value.type != 4 for value in values)
            or hashlib.sha256(values[0].string_value.encode()).hexdigest()
            != self.model.digest
        ):
            raise ValueError("MoveIt model digest does not match Model")
        semantic = ET.fromstring(values[1].string_value)
        groups = {group.attrib["name"]: group for group in semantic.findall("group")}
        resolved = {}

        def resolve(name, visiting=()):
            if name in resolved:
                return resolved[name]
            if name in visiting or name not in groups:
                raise ValueError(f"invalid MoveIt planning group {name}")
            joints = []
            for item in groups[name]:
                if item.tag == "joint":
                    joints.append(item.get("name"))
                elif item.tag == "group":
                    joints.extend(resolve(item.get("name"), (*visiting, name)))
                elif item.tag == "chain":
                    matches = [
                        d.chain.urdf_joints
                        for d in self._model.chains.values()
                        if (d.chain.base, d.chain.tip)
                        == (item.get("base_link"), item.get("tip_link"))
                    ]
                    if len(matches) != 1:
                        raise ValueError(f"MoveIt group {name} has an undeclared chain")
                    joints.extend(matches[0])
            resolved[name] = tuple(dict.fromkeys(joints))
            return resolved[name]

        for name, description in self._model.chains.items():
            if resolve(name) != description.chain.urdf_joints:
                raise ValueError(f"MoveIt model group {name} does not match Chain")
        self._groups = {name: resolve(name) for name in groups}

    @property
    def joint_limits(self):
        return dict(self._model.bounds)

    def _group(self, name):
        joints = self._groups.get(name, ())
        aliases = {
            urdf: public
            for chain in self.model.chains
            for public, urdf in zip(chain.joints, chain.urdf_joints)
        }
        if not joints or any(joint not in aliases for joint in joints):
            raise ValueError(
                f"planning group {name!r} must contain declared arm joints"
            )
        return joints, tuple(aliases[joint] for joint in joints)

    @staticmethod
    def _state(positions, *, is_diff=False):
        from moveit_msgs.msg import RobotState
        from sensor_msgs.msg import JointState

        return RobotState(
            joint_state=JointState(
                name=list(positions), position=list(positions.values())
            ),
            is_diff=is_diff,
        )

    def _chain_state(self, description, q):
        state = dict(self._model.reference)
        state.update(zip(description.chain.urdf_joints, q))
        return self._state(state)

    @staticmethod
    def _positions(state):
        if len(state.name) != len(state.position) or len(set(state.name)) != len(
            state.name
        ):
            raise RuntimeError("MoveIt returned malformed joint state")
        if not np.all(np.isfinite(state.position)):
            raise RuntimeError("MoveIt returned non-finite joint state")
        return dict(zip(state.name, state.position))

    def _fk_pose(self, state, tip, frame):
        from moveit_msgs.srv import GetPositionFK
        from std_msgs.msg import Header

        internal = frame in self._model.links and frame != self._root
        requested_frame = self._root if internal else frame
        links = [tip, frame] if internal else [tip]
        res = self._call(
            self._fk,
            GetPositionFK.Request(
                header=Header(frame_id=requested_frame),
                fk_link_names=links,
                robot_state=self._state(state),
            ),
        )
        if (
            res.error_code.val != 1
            or res.fk_link_names != links
            or len(res.pose_stamped) != len(links)
        ):
            raise RuntimeError(f"MoveIt FK failed: {res.error_code.val}")
        poses = []
        for stamped in res.pose_stamped:
            if stamped.header.frame_id != requested_frame:
                raise RuntimeError("MoveIt FK returned an unexpected frame")
            p, r = stamped.pose.position, stamped.pose.orientation
            quaternion = np.array([r.x, r.y, r.z, r.w])
            if not np.all(np.isfinite(quaternion)) or not np.isclose(
                np.linalg.norm(quaternion), 1, atol=1e-5
            ):
                raise RuntimeError("MoveIt FK returned an invalid rotation")
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
            pose[:3, 3] = [p.x, p.y, p.z]
            poses.append(transform(pose))
        return np.linalg.inv(poses[1]) @ poses[0] if internal else poses[0]

    def _pose_in_root(self, state, pose, frame):
        if frame in self._model.links and frame != self._root:
            return self._fk_pose(state, frame, self._root) @ pose, self._root
        return pose, frame

    def fk(self, chain, q):
        description = self._model.chain(chain)
        q = description.joints(q)
        self._check_model()
        state = {**self._model.reference, **dict(zip(description.chain.urdf_joints, q))}
        return self._fk_pose(state, description.chain.tip, description.chain.base)

    def ik(self, chain, pose, seed):
        from geometry_msgs.msg import PoseStamped
        from moveit_msgs.srv import GetPositionIK

        description = self._model.chain(chain)
        pose, seed = transform(pose), description.joints(seed)
        self._check_model()
        state = {
            **self._model.reference,
            **dict(zip(description.chain.urdf_joints, seed)),
        }
        requested_pose, frame = self._pose_in_root(state, pose, description.chain.base)
        stamped = PoseStamped()
        stamped.header.frame_id = frame
        stamped.pose.position.x, stamped.pose.position.y, stamped.pose.position.z = (
            requested_pose[:3, 3].tolist()
        )
        rotation = Rotation.from_matrix(requested_pose[:3, :3]).as_quat().tolist()
        (
            stamped.pose.orientation.x,
            stamped.pose.orientation.y,
            stamped.pose.orientation.z,
            stamped.pose.orientation.w,
        ) = rotation
        request = GetPositionIK.Request()
        request.ik_request.group_name = chain
        request.ik_request.ik_link_name = description.chain.tip
        request.ik_request.robot_state = self._chain_state(description, seed)
        request.ik_request.pose_stamped = stamped
        request.ik_request.avoid_collisions = False
        request.ik_request.timeout.sec, request.ik_request.timeout.nanosec = divmod(
            round(self.timeout_s * 0.8 * 1e9), 10**9
        )
        res = self._call(self._ik, request)
        if res.error_code.val != 1:
            raise IKError(f"MoveIt IK failed: {res.error_code.val}")
        try:
            positions = self._positions(res.solution.joint_state)
            q = description.joints(
                [positions[name] for name in description.chain.urdf_joints]
            )
        except (ValueError, KeyError, RuntimeError) as error:
            raise IKError(f"MoveIt IK returned invalid joints: {error}") from error
        if not reaches(self.fk(chain, q), pose):
            raise IKError("MoveIt IK did not reach the requested pose")
        return q

    @staticmethod
    def _pose_message(pose):
        from geometry_msgs.msg import Pose

        result = Pose()
        result.position.x, result.position.y, result.position.z = pose[:3, 3].tolist()
        q = Rotation.from_matrix(pose[:3, :3]).as_quat().tolist()
        (
            result.orientation.x,
            result.orientation.y,
            result.orientation.z,
            result.orientation.w,
        ) = q
        return result

    @staticmethod
    def _joint_constraints(bounds):
        from moveit_msgs.msg import Constraints, JointConstraint

        return Constraints(
            joint_constraints=[
                JointConstraint(
                    joint_name=name,
                    position=float((low + high) / 2),
                    tolerance_below=float((high - low) / 2),
                    tolerance_above=float((high - low) / 2),
                    weight=1.0,
                )
                for name, (low, high) in bounds.items()
            ]
        )

    def plan(
        self,
        group,
        start,
        goal,
        *,
        limits=None,
        pipeline="ompl",
        planner="",
        joint_bounds=None,
        seed=None,
        reference_frame=None,
        target_frame=None,
        planning_time_s=None,
        attempts=1,
        velocity_scale=1.0,
        acceleration_scale=1.0,
        joint_tolerance=1e-5,
        position_tolerance_m=1e-4,
        orientation_tolerance_rad=1e-3,
        ik_timeout_s=0.1,
    ):
        from geometry_msgs.msg import PoseStamped
        from moveit_msgs.msg import (
            Constraints,
            PositionConstraint,
            OrientationConstraint,
            BoundingVolume,
        )
        from moveit_msgs.srv import GetMotionPlan, GetPositionIK
        from shape_msgs.msg import SolidPrimitive
        from std_msgs.msg import Header

        planning_time_s = (
            self.timeout_s * 0.8 if planning_time_s is None else planning_time_s
        )
        if (
            not all(
                np.isfinite(v) and v > 0
                for v in (
                    planning_time_s,
                    joint_tolerance,
                    position_tolerance_m,
                    orientation_tolerance_rad,
                    ik_timeout_s,
                )
            )
            or not 0 < velocity_scale <= 1
            or not 0 < acceleration_scale <= 1
            or not isinstance(attempts, int)
            or attempts < 1
        ):
            raise ValueError("invalid planning options")
        self._check_model()
        joints, aliases = self._group(group)
        velocity_limit = np.array(
            [
                float(self._model.joints[name].find("limit").get("velocity"))
                for name in joints
            ]
        )
        state, adjustments = self._model.state(start)
        bounds = {name: self._model.bounds[name] for name in joints}
        for name, interval in (joint_bounds or {}).items():
            low, high = interval
            if name not in bounds or not np.isfinite([low, high]).all() or low > high:
                raise ValueError("invalid joint path bounds")
            bounds[name] = max(bounds[name][0], low), min(bounds[name][1], high)
        if any(not low <= state[name] <= high for name, (low, high) in bounds.items()):
            raise ValueError("start violates joint path bounds")
        constraints = self._joint_constraints(
            {name: bounds[name] for name in (joint_bounds or {})}
        )
        pose = None
        if isinstance(goal, Mapping):
            if set(goal) != set(joints):
                raise ValueError(
                    "joint goal must name every joint in the planning group"
                )
            target = np.array([goal[name] for name in joints], dtype=float)
        elif np.shape(goal) == (4, 4):
            pose = transform(goal)
            description = self._model.chain(group)
            reference_frame = reference_frame or description.chain.base
            target_frame = target_frame or description.chain.tip
            if target_frame != description.chain.tip:
                raise ValueError("pose target must use the declared chain tip")
            requested_pose, frame = self._pose_in_root(state, pose, reference_frame)
            stamped = PoseStamped(
                header=Header(frame_id=frame), pose=self._pose_message(requested_pose)
            )
            target = None
            if planner != "LIN":
                ik_state = dict(state)
                if seed is not None:
                    if set(seed) != set(joints):
                        raise ValueError(
                            "IK seed must name every joint in the planning group"
                        )
                    ik_state.update(seed)
                ik_state, _ = self._model.state(ik_state)
                req = GetPositionIK.Request()
                req.ik_request.group_name, req.ik_request.ik_link_name = (
                    group,
                    target_frame,
                )
                req.ik_request.robot_state = self._state(ik_state, is_diff=True)
                req.ik_request.pose_stamped = stamped
                req.ik_request.constraints = constraints
                req.ik_request.avoid_collisions = True
                req.ik_request.timeout.sec, req.ik_request.timeout.nanosec = divmod(
                    round(ik_timeout_s * 1e9), 10**9
                )
                res = self._call(self._ik, req)
                if res.error_code.val != 1:
                    raise PlanningError(f"MoveIt IK failed: {res.error_code.val}")
                solution = self._positions(res.solution.joint_state)
                if not set(joints) <= set(solution):
                    raise PlanningError("IK returned incomplete joint state")
                target = np.array([solution[name] for name in joints])
            elif seed is not None:
                raise ValueError("LIN uses the measured start, not an IK seed")
        else:
            target = np.asarray(goal, dtype=float)
        if target is not None:
            if (
                target.shape != (len(joints),)
                or not np.isfinite(target).all()
                or any(
                    not bounds[name][0] <= value <= bounds[name][1]
                    for name, value in zip(joints, target)
                )
            ):
                raise ValueError("goal must lie within joint bounds")
            goal_constraints = self._joint_constraints(
                {
                    name: (value - joint_tolerance, value + joint_tolerance)
                    for name, value in zip(joints, target)
                }
            )
        else:
            goal_constraints = Constraints(
                position_constraints=[
                    PositionConstraint(
                        header=stamped.header,
                        link_name=target_frame,
                        constraint_region=BoundingVolume(
                            primitives=[
                                SolidPrimitive(
                                    type=SolidPrimitive.SPHERE,
                                    dimensions=[float(position_tolerance_m)],
                                )
                            ],
                            primitive_poses=[stamped.pose],
                        ),
                        weight=1.0,
                    )
                ],
                orientation_constraints=[
                    OrientationConstraint(
                        header=stamped.header,
                        link_name=target_frame,
                        orientation=stamped.pose.orientation,
                        absolute_x_axis_tolerance=float(orientation_tolerance_rad),
                        absolute_y_axis_tolerance=float(orientation_tolerance_rad),
                        absolute_z_axis_tolerance=float(orientation_tolerance_rad),
                        weight=1.0,
                    )
                ],
            )
        request = GetMotionPlan.Request()
        motion = request.motion_plan_request
        motion.group_name, motion.pipeline_id, motion.planner_id = (
            group,
            pipeline,
            planner,
        )
        motion.start_state = self._state(state, is_diff=True)
        motion.allowed_planning_time, motion.num_planning_attempts = (
            float(planning_time_s),
            attempts,
        )
        motion.max_velocity_scaling_factor = float(velocity_scale)
        if limits is not None:
            requested_velocity, requested_acceleration = limits.arrays(len(joints))
            motion.max_velocity_scaling_factor = float(
                min(velocity_scale, np.min(requested_velocity / velocity_limit))
            )
            velocity_limit = np.minimum(velocity_limit, requested_velocity)
        motion.max_acceleration_scaling_factor = float(acceleration_scale)
        motion.goal_constraints, motion.path_constraints = (
            [goal_constraints],
            constraints,
        )
        result = self._call(self._plan, request).motion_plan_response
        if result.error_code.val != 1:
            raise PlanningError(f"MoveIt planning failed: {result.error_code.val}")
        actual_start = self._positions(result.trajectory_start.joint_state)
        if any(
            name not in actual_start or abs(actual_start[name] - value) > 1e-6
            for name, value in state.items()
        ):
            raise PlanningError("MoveIt changed the requested start state")
        native = result.trajectory.joint_trajectory
        names = native.joint_names
        if (
            result.group_name != group
            or len(set(names)) != len(names)
            or not set(joints) <= set(names)
            or not set(names) <= set(state)
            or result.trajectory.multi_dof_joint_trajectory.points
        ):
            raise PlanningError("MoveIt returned an unexpected trajectory group")
        try:
            arrays = {}
            for field in ("positions", "velocities", "accelerations"):
                rows = [getattr(point, field) for point in native.points]
                if field != "positions" and all(not row for row in rows):
                    arrays[field] = None
                    continue
                values = np.asarray(rows, dtype=float)
                if (
                    values.shape != (len(native.points), len(names))
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"malformed {field}")
                for index, name in enumerate(names):
                    if name not in joints and not np.allclose(
                        values[:, index],
                        state[name] if field == "positions" else 0.0,
                        atol=1e-6,
                        rtol=0,
                    ):
                        raise ValueError(
                            "MoveIt moved a joint outside the requested group"
                        )
                arrays[field] = values[:, [names.index(name) for name in joints]]
            times = [
                point.time_from_start.sec + point.time_from_start.nanosec / 1e9
                for point in native.points
            ]
            trajectory = Trajectory(
                aliases,
                times,
                arrays.pop("positions"),
                self.model.digest,
                adjustments,
                **arrays,
            )
        except (ValueError, TypeError) as error:
            raise PlanningError(f"invalid MoveIt trajectory: {error}") from error
        if not np.allclose(
            trajectory.positions[0], [state[name] for name in joints], atol=1e-6, rtol=0
        ):
            raise PlanningError("MoveIt trajectory does not begin at requested start")
        if target is not None and not np.allclose(
            trajectory.positions[-1], target, atol=joint_tolerance + 1e-8, rtol=0
        ):
            raise PlanningError("MoveIt trajectory does not reach joint goal")
        if pose is not None:
            actual = self._fk_pose(
                {**state, **dict(zip(joints, trajectory.positions[-1]))},
                target_frame,
                reference_frame,
            )
            if (
                np.linalg.norm(actual[:3, 3] - pose[:3, 3])
                > position_tolerance_m + 1e-8
                or Rotation.from_matrix(actual[:3, :3].T @ pose[:3, :3]).magnitude()
                > orientation_tolerance_rad + 1e-8
            ):
                raise PlanningError("MoveIt trajectory does not reach pose goal")
        low, high = trajectory.bounds()
        if any(
            low[i] < bounds[name][0] - 1e-8 or high[i] > bounds[name][1] + 1e-8
            for i, name in enumerate(joints)
        ):
            raise PlanningError(
                "MoveIt trajectory exceeds joint path bounds between samples"
            )
        low, high = trajectory.bounds(1)
        if np.any(np.maximum(abs(low), abs(high)) > velocity_limit + 1e-6):
            raise PlanningError(
                "MoveIt trajectory exceeds joint velocity limits between samples"
            )
        if limits is not None:
            if trajectory.velocities is None or trajectory.accelerations is None:
                raise PlanningError(
                    "absolute motion limits require timed velocity and acceleration"
                )
            low, high = trajectory.bounds(2)
            if np.any(np.maximum(abs(low), abs(high)) > requested_acceleration + 1e-6):
                raise PlanningError(
                    "MoveIt trajectory exceeds requested acceleration limits"
                )
        return trajectory

"""PyRoki kinematics and empty-environment point-to-point trajectories."""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO

import numpy as np

from ..core.kinematics import IKError
from ..core.motion import MotionLimits, PlanningError, Trajectory
from ._model import RobotModel, reaches, transform


class Pyroki:
    def __init__(self, model, *, start_state_tolerance=0.0):
        self.model = model
        self._model = RobotModel(model, start_state_tolerance=start_state_tolerance)
        self._solvers = {}

    def _solver(self, chain):
        if chain not in self._solvers:
            self._solvers[chain] = _ChainSolver(self._model.chain(chain))
        return self._solvers[chain]

    def fk(self, chain, q):
        return self._solver(chain).fk(self._model.chain(chain).joints(q))

    def ik(self, chain, pose, seed):
        description = self._model.chain(chain)
        return self._solver(chain).ik(transform(pose), description.joints(seed))

    @property
    def joint_limits(self):
        return dict(self._model.bounds)

    def plan(
        self,
        chain,
        start,
        goal,
        *,
        limits,
        seed=None,
        joint_bounds=None,
        velocity_scale=1.0,
        acceleration_scale=1.0,
    ):
        names = (chain,) if isinstance(chain, str) else tuple(chain)
        descriptions = [self._model.chain(name) for name in names]
        joints = tuple(joint for d in descriptions for joint in d.chain.urdf_joints)
        public = tuple(joint for d in descriptions for joint in d.chain.joints)
        if (
            not joints
            or len(set(joints)) != len(joints)
            or len(set(public)) != len(public)
        ):
            raise ValueError("planning requires nonempty, disjoint chains")
        if any(
            not np.isfinite(scale) or not 0 < scale <= 1
            for scale in (velocity_scale, acceleration_scale)
        ):
            raise ValueError("velocity and acceleration scales must be in (0, 1]")
        state, adjustments = self._model.state(start)
        q = np.array([state[name] for name in joints])
        lower = np.concatenate([d.lower for d in descriptions])
        upper = np.concatenate([d.upper for d in descriptions])
        for name, (low, high) in (joint_bounds or {}).items():
            if name not in joints or np.isnan(low) or np.isnan(high) or low > high:
                raise ValueError("invalid active-joint bound")
            index = joints.index(name)
            lower[index], upper[index] = max(lower[index], low), min(upper[index], high)
        if np.any(lower > upper) or np.any((q < lower) | (q > upper)):
            raise ValueError("measured start violates joint bounds")
        if len(names) > 1 and not isinstance(goal, Mapping):
            raise ValueError("multi-chain plans require a named joint goal")
        if isinstance(goal, Mapping):
            if set(goal) != set(joints):
                raise ValueError("joint goal must name every active URDF joint")
            goal = [goal[name] for name in joints]
        goal = np.asarray(goal, dtype=float)
        try:
            if goal.shape == (4, 4):
                if len(names) != 1:
                    raise ValueError("pose goals require a single chain")
                target = self.ik(names[0], goal, q if seed is None else seed)
            else:
                if seed is not None:
                    raise ValueError("IK seed requires a pose goal")
                target = goal
        except IKError as error:
            raise PlanningError(str(error)) from error
        if (
            target.shape != q.shape
            or not np.all(np.isfinite(target))
            or np.any((target < lower) | (target > upper))
        ):
            error_type = PlanningError if goal.shape == (4, 4) else ValueError
            raise error_type("goal violates joint bounds")
        velocity, acceleration = limits.arrays(len(joints))
        bounded = MotionLimits(
            np.minimum(velocity, np.concatenate([d.velocity for d in descriptions]))
            * velocity_scale,
            acceleration * acceleration_scale,
        )
        return Trajectory.from_path(
            public,
            [q, target],
            bounded,
            model_digest=self.model.digest,
            start_adjustments=adjustments,
        )


class _ChainSolver:
    def __init__(self, description):
        import jax
        import jax.numpy as jnp
        import jaxlie
        import jaxls
        import pyroki as pk
        import yourdfpy

        self.description = description
        urdf = yourdfpy.URDF.load(
            BytesIO(description.urdf.encode()),
            load_meshes=False,
            build_scene_graph=True,
            load_collision_meshes=False,
        )
        robot = pk.Robot.from_urdf(urdf)
        names = tuple(robot.joints.actuated_names)
        self._indices = np.array(
            [names.index(name) for name in description.chain.urdf_joints]
        )
        self._inverse = np.argsort(self._indices)
        tip = robot.links.names.index(description.chain.tip)

        @jax.jit
        def forward(q):
            return jaxlie.SE3(robot.forward_kinematics(q)[tip]).as_matrix()

        @jax.jit
        def inverse(target, initial, seed):
            var = robot.joint_var_cls(0)
            problem = jaxls.LeastSquaresProblem(
                [
                    pk.costs.pose_cost_analytic_jac(
                        robot,
                        var,
                        jaxlie.SE3.from_matrix(target),
                        jnp.array(tip),
                        pos_weight=50.0,
                        ori_weight=10.0,
                    ),
                    pk.costs.limit_constraint(robot, var),
                    pk.costs.rest_cost(var, seed, jnp.array(1e-4)),
                ],
                [var],
            ).analyze()
            solution = problem.solve(
                initial_vals=jaxls.VarValues.make((var.with_value(initial),)),
                verbose=False,
                linear_solver="dense_cholesky",
                termination=jaxls.TerminationConfig(max_iterations=100),
            )
            return solution[var]

        self._forward, self._inverse_solve = forward, inverse

    def fk(self, q):
        return np.asarray(self._forward(q[self._inverse]), dtype=float)

    def ik(self, target, seed):
        if reaches(self.fk(seed), target):
            return seed.copy()
        rng = np.random.default_rng(0)
        candidates = [seed, (self.description.lower + self.description.upper) / 2]
        candidates.extend(
            rng.uniform(self.description.lower, self.description.upper, (2, len(seed)))
        )
        for initial in candidates:
            q = np.asarray(
                self._inverse_solve(
                    target, initial[self._inverse], seed[self._inverse]
                ),
                dtype=float,
            )[self._indices]
            if not np.all(np.isfinite(q)):
                continue
            q = np.clip(q, self.description.lower, self.description.upper)
            if reaches(self.fk(q), target):
                return q
        raise IKError(
            f"{self.description.chain.name}: no solution within pose tolerances"
        )

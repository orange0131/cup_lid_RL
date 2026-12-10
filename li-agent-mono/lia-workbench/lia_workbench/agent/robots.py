"""Optional robotd and embodiment adapter; device and model units stay here."""

from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import time
import uuid

import numpy as np

from .._live import present


class RobotAdapter:
    def __init__(self, body, config, *, on_observation=lambda observation: None):
        self.body, self.config = body, config
        self.on_observation = on_observation
        self.names = tuple(body.info.action_space.semantics.dim_labels)
        if set(config.joint_tolerances) - set(self.names):
            raise ValueError("joint_tolerances contain unknown device joints")
        self.tolerances = {
            name: config.joint_tolerances.get(name, config.tolerance)
            for name in self.names
        }
        if body.info.action_space.semantics.control_mode != "joint_pos":
            raise ValueError("only explicit joint_pos actions are supported")
        self.groups = {chain.name: list(chain.joints) for chain in body.model.chains}
        self.groups.update(config.groups)
        self.groups.setdefault("all", list(self.names))
        if any(set(group) - set(self.names) for group in self.groups.values()):
            raise ValueError("configured groups contain unknown device joints")
        self.coordinates = {c.joint: c for c in body.model.state_coordinates}
        self._initial_identity = self.identity
        self._plans = {}
        self._solver = None

    @property
    def identity(self):
        return hashlib.sha256(
            json.dumps(
                {
                    "digest": self.body.model.digest,
                    "coordinates": [
                        asdict(c) for c in self.body.model.state_coordinates
                    ],
                    "groups": self.groups,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def describe(self):
        info = self.body.info
        return dict(
            name=info.name,
            joints=list(self.names),
            lower=info.action_space.low.tolist(),
            upper=info.action_space.high.tolist(),
            groups=self.groups,
            units={f.key: f.unit for f in info.observation_space.state.fields},
            cameras=present([asdict(c) for c in info.observation_space.cameras]),
            model_digest=self.body.model.digest,
            model_identity=self.identity,
            chains=[asdict(c) for c in self.body.model.chains],
            control_hz=info.control_hz,
            simulated=info.is_simulated,
            preparation_effects=self.config.prepare_effects,
            limits=asdict(self.config),
            computation=dict(
                backend=self.config.backend,
                collision_checked=False,
                scope="empty environment; no collision check",
            ),
            unselected_joints="held at measured start in device coordinates",
            hold_tolerances=dict(getattr(self.body, "hold_tolerances", {})),
            stop_evidence="embodiment stop contract; process exit is not confirmation",
        )

    def prepare(self):
        from inspect_robots.scene import Scene

        self.body.reset(Scene(id="direct-control", instruction=""))
        return self.observe(cameras=[])

    def record_metadata(self):
        return dict(
            event="robot.prepared",
            joint_names=list(self.names),
            model=asdict(self.body.model),
            model_digest=self.body.model.digest,
        )

    def _sample(self, *, record=True):
        observation = self.body.get_observation()
        values = np.asarray(observation.state["joint_pos"], dtype=float)
        if values.shape != (len(self.names),) or not np.all(np.isfinite(values)):
            raise ValueError("joint feedback has invalid shape or values")
        age = self.body.clock.now_ns() / 1e9 - observation.state_time
        if not np.isfinite(age) or age < -0.05 or age > self.config.feedback_age_s:
            raise ValueError("joint feedback is stale or belongs to a different clock")
        if record:
            self.on_observation(
                dict(
                    images=dict(observation.images),
                    state=dict(observation.state),
                    instruction=observation.instruction,
                    image_times=dict(observation.image_times),
                    state_time=observation.state_time,
                    extra=dict(observation.extra),
                )
            )
        return observation, dict(zip(self.names, values.tolist()))

    def observe(self, cameras=None, max_image_bytes=2 * 1024**2, max_image_edge=1024):
        from PIL import Image
        import base64

        observation, positions = self._sample()
        selected = list(observation.images) if cameras is None else cameras
        if len(selected) != len(set(selected)) or set(selected) - set(
            observation.images
        ):
            raise ValueError("requested cameras are unavailable or duplicated")
        images, used = [], 0
        for name in selected:
            array = np.asarray(observation.images[name])
            if array.dtype != np.uint8 or array.ndim not in (2, 3):
                raise ValueError("camera preview requires uint8 images")
            frame = Image.fromarray(array)
            frame.thumbnail((max_image_edge, max_image_edge))
            output = BytesIO()
            frame.save(output, format="PNG")
            encoded = output.getvalue()
            used += len(encoded)
            if used > max_image_bytes:
                raise ValueError(
                    "selected camera images exceed configured response limit; select fewer cameras or a smaller image size"
                )
            images.append(
                dict(
                    camera=name,
                    mime_type="image/png",
                    data=base64.b64encode(encoded).decode(),
                    source_time=observation.image_times.get(name),
                    clock_id=self.body.clock.id,
                    size=list(frame.size),
                )
            )
        return dict(
            positions=positions,
            state=present(observation.state),
            source_time=observation.state_time,
            clock_id=self.body.clock.id,
            sample_metadata=present(observation.extra),
            images=images,
            synchronized=False,
            model_identity=self.identity,
        )

    def _measured_start(self, positions):
        from lia_robots.core.limits import JointBounds

        space = self.body.info.action_space
        bounds = JointBounds(
            self.names,
            space.low,
            space.high,
            tolerance=getattr(self.body, "hold_tolerances", {}),
        )
        corrected, changes = bounds.normalize([positions[name] for name in self.names])
        return dict(zip(self.names, corrected, strict=True)), [
            asdict(c) for c in changes
        ]

    def _target(self, group, targets, positions):
        from lia_robots.core.limits import JointBounds

        if group not in self.groups or set(targets) != set(self.groups[group]):
            raise ValueError(
                "target must name exactly every joint in the selected group"
            )
        result = {**positions, **targets}
        values = np.array([result[name] for name in self.names], dtype=float)
        space = self.body.info.action_space
        JointBounds(self.names, space.low, space.high).check(values)
        return result

    def plan(self, group, targets, *, require_backend=True):
        from lia_robots.core.motion import MotionLimits, Trajectory

        if require_backend and self.config.backend is None:
            raise RuntimeError("compute backend is not configured")
        observation, measured = self._sample()
        positions, adjustments = self._measured_start(measured)
        goal = self._target(group, targets, positions)
        start_model, goal_model = (
            self.body.model.state(positions),
            self.body.model.state(goal),
        )
        names = self.groups[group]
        scales = np.array([abs(self.coordinates[name].scale) for name in names])
        velocity = np.full(len(names), self.config.velocity)
        max_step = self.body.info.action_space.semantics.max_step
        if max_step:
            for i, name in enumerate(names):
                maximum = max_step[self.names.index(name)]
                if maximum is not None:
                    velocity[i] = min(velocity[i], maximum * self.body.info.control_hz)
        limits = MotionLimits(velocity * scales, self.config.acceleration * scales)
        model_names = [self.coordinates[name].model_joint for name in names]
        if require_backend and group in {c.name for c in self.body.model.chains}:
            trajectory = self._compute().plan(
                group,
                start_model,
                [goal_model[name] for name in model_names],
                limits=limits,
            )
        else:
            trajectory = Trajectory.from_path(
                names,
                [
                    [state[name] for name in model_names]
                    for state in (start_model, goal_model)
                ],
                limits,
                model_digest=self.body.model.digest,
            )
        plan_id = uuid.uuid4().hex
        result = dict(
            plan_id=plan_id,
            model_digest=self.body.model.digest,
            model_identity=self.identity,
            group=group,
            start=positions,
            measured_start=measured,
            start_adjustments=adjustments,
            goal=goal,
            duration_s=trajectory.duration,
            valid_for_s=self.config.plan_valid_s,
            source_time=observation.state_time,
            clock_id=self.body.clock.id,
            frame="URDF chain base; trajectory positions in URDF units",
            velocity=limits.velocity.tolist(),
            acceleration=limits.acceleration.tolist(),
            collision_checked=False,
            execution="sampled step commands; explicit execution required",
        )
        self._plans[plan_id] = (result, trajectory, time.monotonic())
        if len(self._plans) > 128:
            del self._plans[next(iter(self._plans))]
        return result

    def _compute(self):
        if self.identity != self._initial_identity:
            raise ValueError("robot model changed; reopen control before computation")
        if self.config.backend is None:
            raise RuntimeError("compute backend is not configured")
        if self._solver is None:
            from lia_robots.planning.pyroki import Pyroki

            self._solver = Pyroki(self.body.model)
        return self._solver

    def fk(self, group, positions=None):
        if positions is None:
            _, positions = self._sample()
            positions, _ = self._measured_start(positions)
        state = self.body.model.state(positions)
        chain = self._chain(group)
        pose = self._compute().fk(group, [state[name] for name in chain.urdf_joints])
        return dict(
            pose=pose.tolist(),
            frame=chain.base,
            tip=chain.tip,
            model_identity=self.identity,
            collision_checked=False,
        )

    def ik(self, group, pose):
        _, positions = self._sample()
        positions, adjustments = self._measured_start(positions)
        state = self.body.model.state(positions)
        chain = self._chain(group)
        result = self._compute().ik(
            group, pose, [state[name] for name in chain.urdf_joints]
        )
        target = {
            name: float(
                (value - self.coordinates[name].offset) / self.coordinates[name].scale
            )
            for name, value in zip(chain.joints, result, strict=True)
        }
        self._target(group, target, positions)
        return dict(
            targets=target,
            seed_adjustments=adjustments,
            frame=chain.base,
            tip=chain.tip,
            model_identity=self.identity,
            collision_checked=False,
        )

    def _chain(self, group):
        for chain in self.body.model.chains:
            if chain.name == group:
                return chain
        raise ValueError("selected group does not support FK or IK")

    def execute(self, plan_id, cancelled, feedback):
        from inspect_robots.types import Action

        if plan_id not in self._plans:
            raise ValueError(
                "unknown plan; plans belong to the creating control session"
            )
        plan, trajectory, created = self._plans[plan_id]
        if (
            time.monotonic() - created > self.config.plan_valid_s
            or plan["model_identity"] != self.identity
        ):
            raise ValueError("plan expired or model changed; observe and plan again")
        _, actual = self._sample()
        if any(
            abs(actual[name] - value) > self.tolerances[name]
            for name, value in plan["measured_start"].items()
        ):
            raise ValueError("plan start state mismatch; observe and plan again")
        started_wall = time.monotonic()
        started_clock = previous_clock = self.body.clock.now_ns()
        final_sent = False
        submitted = False
        while True:
            if cancelled.is_set():
                raise InterruptedError("operation cancelled")
            if time.monotonic() - started_wall >= self.config.operation_timeout_s:
                raise TimeoutError("motion deadline exceeded")
            now = self.body.clock.now_ns()
            if now < previous_clock:
                raise RuntimeError("robot clock moved backwards")
            previous_clock = now
            elapsed = (now - started_clock) / 1e9
            q, _, _ = trajectory.sample(min(elapsed, trajectory.duration))
            command = dict(plan["start"])
            for name, value in zip(trajectory.joints, q, strict=True):
                coordinate = self.coordinates[name]
                command[name] = float((value - coordinate.offset) / coordinate.scale)
            if cancelled.is_set():
                raise InterruptedError("operation cancelled")
            action = [command[name] for name in self.names]
            feedback(
                dict(
                    event="robot.command",
                    action=action,
                    submitted=None,
                    source_time=now / 1e9,
                    clock_id=self.body.clock.id,
                )
            )
            if not submitted:
                feedback(
                    dict(
                        submitted=None,
                        sequence_complete=False,
                        feedback_reached=None,
                        stop_confirmed=None,
                        task_success=None,
                    )
                )
            self.body.step(Action(np.array(action)))
            submitted = True
            final_sent |= elapsed >= trajectory.duration
            observation, positions = self._sample()
            errors = {
                name: positions[name] - value for name, value in plan["goal"].items()
            }
            reached = final_sent and all(
                abs(value) <= self.tolerances[name] for name, value in errors.items()
            )
            result = dict(
                submitted=True,
                sequence_complete=final_sent,
                feedback_reached=reached,
                stop_confirmed=None,
                task_success=None,
                feedback=dict(
                    positions=positions,
                    error=errors,
                    tolerances=self.tolerances,
                    source_time=observation.state_time,
                    clock_id=self.body.clock.id,
                ),
            )
            feedback(result)
            if reached:
                result.update(self.stop())
                feedback(result)
                return result

    def stop(self):
        self.body.stop()
        first, positions = self._sample(record=False)
        started = time.monotonic()
        deadline = started + self.config.stop_timeout_s
        sample_count = 1
        last = first
        changes = dict.fromkeys(self.names, 0.0)
        while time.monotonic() < deadline:
            time.sleep(0.02)
            observation, current = self._sample(record=False)
            if observation.state_time <= last.state_time:
                continue
            sample_count += 1
            last = observation
            changes = {
                name: max(changes[name], abs(current[name] - positions[name]))
                for name in self.names
            }
            if observation.state_time - first.state_time >= 0.2:
                break
        evidence = dict(
            kind="embodiment stop plus sampled joint hold",
            sample_count=sample_count,
            first_source_time=first.state_time,
            last_source_time=last.state_time,
            wall_sample_elapsed_s=time.monotonic() - started,
            source_span_s=last.state_time - first.state_time,
            clock_id=self.body.clock.id,
            max_position_change=max(changes.values()),
            position_changes=changes,
            tolerances=self.tolerances,
            tolerance=self.config.tolerance,
            continuous_stationarity_proven=False,
        )
        if (
            sample_count < 2
            or last.state_time - first.state_time < 0.2
            or any(changes[name] > self.tolerances[name] for name in self.names)
        ):
            raise RuntimeError(
                "stop lacks fresh measured hold evidence: " + json.dumps(evidence)
            )
        return dict(stop_confirmed=True, stop_evidence=evidence)

    def close(self):
        self.body.close()


def connect(config, robot_id, *, on_observation=lambda observation: None):
    from lia_robots.robots.remote import RemoteEmbodiment

    token = (
        config.robotd_token_file.read_text().strip()
        if config.robotd_token_file
        else None
    )
    return RobotAdapter(
        RemoteEmbodiment(
            config.endpoint,
            robot_id=robot_id,
            timeout_s=config.rpc_timeout_s,
            token=token,
        ),
        config.robots[robot_id],
        on_observation=on_observation,
    )


def list_robots(config):
    from lia_robots.daemon.client import DaemonClient

    token = (
        config.robotd_token_file.read_text().strip()
        if config.robotd_token_file
        else None
    )
    return [
        entry
        for entry in DaemonClient(
            config.endpoint, timeout_s=config.rpc_timeout_s, token=token
        ).request("robot.list")
        if entry["robot_id"] in config.robots
    ]

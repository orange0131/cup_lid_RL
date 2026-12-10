"""Compose the lemon-cut task with a local franka_lsharpa_rg20 embodiment."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
import json
import uuid

from lia_workbench import log
from lia_workbench.execution import cancelled
from lia_workbench.integrations.model import stage_model


class _Cancellation:
    def is_set(self):
        return cancelled()


@contextmanager
def experiment(config):
    from inspect_robots.approver import ChainApprover
    from inspect_robots.scene import Scene
    from lia_policies.lemon_cut import (
        MoveItLemonCutPolicy,
        PolicyCancelled,
        PolicyData,
        PyrokiLemonCutPolicy,
    )
    from lia_policies.lemon_cut.perception import Perception
    from lia_robots.core.ros import Ros
    from lia_robots.robots.franka_lsharpa_rg20 import (
        HandPresets,
        config as body_config,
        franka_lsharpa_rg20,
    )
    from lia_robots.robots.gains import ControllerGains
    from lia_workbench.integrations.inspect import episode

    backend = config.get("planner", "moveit")
    if backend not in ("moveit", "pyroki"):
        raise ValueError("planner must be moveit or pyroki")
    robot_path, control_hz = config["robot_config"], config.get("control_hz", 30.0)
    robot_config = body_config(robot_path, control_hz=control_hz)
    data = PolicyData.load(config.get("policy_config"), data_dir=config.get("data_dir"))
    gain_options = dict(config.get("gains", {}))
    gain_options.setdefault("layout", "isaac" if robot_config.use_sim_time else "jtc")
    if robot_config.use_sim_time:
        gain_options.setdefault("node", "/lia_sim")
    if "node" not in gain_options:
        raise ValueError(
            "gains.node must name the controller used by the real embodiment"
        )
    signal, policy = _Cancellation(), None
    with ExitStack() as resources:
        setup = None
        if config.get("reset_scene", robot_config.use_sim_time):
            if not robot_config.use_sim_time:
                raise ValueError("scene reset requires a simulated embodiment")
            from lia_sim.control import SceneControl
            from lia_sim.episode import SceneEpisodes

            setup = SceneEpisodes(resources.enter_context(SceneControl()))
        ros = resources.enter_context(
            Ros(
                "lemon_cut_" + uuid.uuid4().hex[:8],
                use_sim_time=robot_config.use_sim_time,
            )
        )
        perception = Perception(
            clock=ros.clock,
            use_sim_time=robot_config.use_sim_time,
            cancelled=signal,
            on_event=log,
            **config.get("perception", {}),
        )
        resources.callback(perception.close)
        gains = ControllerGains(ros, on_event=log, **gain_options)

        body = franka_lsharpa_rg20(robot_path, setup=setup, control_hz=control_hz)
        guardrails = body.contribute_guardrails(body.info.action_space)
        approver = ChainApprover(*(approver for _, approver in guardrails.approvers))

        def make_policy(body):
            nonlocal policy
            options = {}
            if backend == "moveit":
                from lia_robots.planning.moveit import MoveIt

                motion = MoveIt(body.model, ros, **config.get("moveit", {}))
                policy_type = MoveItLemonCutPolicy
            else:
                from lia_robots.core.motion import MotionLimits
                from lia_robots.planning.pyroki import Pyroki

                settings = dict(config.get("pyroki", {}))
                options["limits"] = MotionLimits(
                    velocity=settings.pop("velocity", 0.5),
                    acceleration=settings.pop("acceleration", 0.8),
                )
                motion = Pyroki(body.model, **settings)
                policy_type = PyrokiLemonCutPolicy
            policy = policy_type(
                body.info,
                data=data,
                perception=perception,
                motion=motion,
                hands=HandPresets(),
                gains=gains,
                cancelled=signal,
                on_stage=log,
                **options,
                **config.get("policy", {}),
            )
            log(
                {
                    "event": "experiment_setup",
                    "planner": backend,
                    "joint_names": body.info.action_space.semantics.dim_labels,
                    "action_semantics": asdict(body.info.action_space.semantics),
                    "state_spec": asdict(body.info.observation_space.state),
                    "body_config": asdict(robot_config),
                    "model": stage_model(asdict(body.model)),
                    "model_digest": body.model.digest,
                    "policy_config": policy.data.config,
                    "recordings": {
                        "cut": len(data.trajectory.points),
                        "post_push": len(data.post_push_trajectory.points),
                    },
                    "trajectory_digests": {
                        name: hashlib.sha256(
                            json.dumps(asdict(trajectory), sort_keys=True).encode()
                        ).hexdigest()
                        for name, trajectory in [
                            ("cut", data.trajectory),
                            ("post_push", data.post_push_trajectory),
                        ]
                    },
                    "gains": gain_options,
                }
            )
            return policy

        scene = Scene("lemon_cut", config.get("instruction", "Cut the lemon"))
        try:
            with episode(
                lambda: body,
                make_policy,
                scene,
                max_steps=config.get("max_steps", 18000),
                seed=config.get("seed"),
                approver=approver,
            ) as records:

                def run_records():
                    try:
                        yield from records
                    except PolicyCancelled:
                        if not cancelled():
                            raise

                yield run_records()
        finally:
            if policy is not None:
                log(
                    {
                        "event": "lemon_cut_result",
                        **policy.result(),
                        "cancelled": cancelled(),
                    }
                )

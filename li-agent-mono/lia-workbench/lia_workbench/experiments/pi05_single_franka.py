"""Compose cap v2.1 inference with Lia observations, execution and recording."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from queue import Empty, Full, Queue
import time

from lia_workbench import log
from lia_workbench.execution import cancelled


def settings(config):
    values = {}
    if config.get("config_file"):
        values.update(json.loads(Path(config["config_file"]).read_text()))
    values.update({key: value for key, value in config.items() if key != "config_file"})
    mode = values.get("mode", "probe")
    if mode not in ("probe", "dry_run", "run", "home", "prepare_hand"):
        raise ValueError("mode must be probe, dry_run, run, home or prepare_hand")
    if mode == "home":
        values["mode"] = mode
        return values
    steps = values.get("max_steps", 2400 if mode == "run" else 3)
    if type(steps) is not int or steps < 1:
        raise ValueError("max_steps must be a positive integer")
    execution_mode = values.get("execution_mode", "step")
    if execution_mode not in ("step", "timed_trajectory"):
        raise ValueError("execution_mode must be step or timed_trajectory")
    values.update(mode=mode, max_steps=steps, execution_mode=execution_mode)
    return values


def _wait_observation(source, timeout_s):
    from lia_robots.robots.franka_single import ObservationNotReady

    deadline = time.monotonic() + timeout_s
    while not cancelled():
        try:
            return source.get_observation()
        except ObservationNotReady:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)
    raise RuntimeError("pi0.5 observation wait cancelled")


def _model_trajectory(body, plan):
    import numpy as np
    from lia_robots.core.motion import Trajectory

    labels = tuple(body.info.action_space.semantics.dim_labels)
    names = tuple(c.model_joint for c in body.model.state_coordinates)
    positions = [
        body.model.state(dict(zip(labels, row, strict=True))) for row in plan.positions
    ]
    times = np.asarray(plan.times, dtype=float)
    action_positions = np.asarray(plan.positions, dtype=float)
    if plan.velocities is not None:
        velocities = plan.velocities
    elif len(times) >= 2:
        secants = np.diff(action_positions, axis=0) / np.diff(times)[:, None]
        velocities = np.empty_like(action_positions)
        velocities[0] = secants[0]
        velocities[-1] = 0.0
        if len(times) > 2:
            velocities[1:-1] = 0.5 * (secants[:-1] + secants[1:])
        handoff = plan.metadata.get("handoff_velocity_rad_s")
        if handoff is not None:
            handoff = np.asarray(handoff, dtype=float)
            if handoff.shape == velocities[0].shape:
                velocities[0] = handoff
        limit = plan.metadata.get("velocity_limit_rad_s")
        if limit is not None:
            velocities = np.clip(velocities, -np.asarray(limit), np.asarray(limit))
    else:
        velocities = None
    model_velocities = (
        None
        if velocities is None
        else np.column_stack(
            [
                velocities[:, labels.index(c.joint)] * c.scale
                for c in body.model.state_coordinates
            ]
        )
    )
    return Trajectory(
        names,
        times,
        np.array([[row[name] for name in names] for row in positions]),
        body.model.digest,
        velocities=model_velocities,
    )


def _stop_body(body):
    try:
        body.stop()
    except BaseException as error:
        log({"event": "stop", "confirmed": False, "error": str(error)})
        raise
    else:
        log({"event": "stop", "confirmed": True})


@contextmanager
def _home_episode(body, cfg, home, *, operation="home", label="Home"):
    import math
    import numpy as np
    from inspect_robots.scene import Scene
    from lia_policies.pi05_single_franka.home import home_plan
    from lia_robots.core.trajectory_execution import (
        TimedTrajectoryControl,
        TrajectoryCompletion,
    )
    from lia_workbench.integrations.inspect import observation_data

    home.validate_action_space(body.info.action_space)

    def observe():
        sample = body.get_observation()
        age = body.clock.now_ns() / 1e9 - sample.state_time
        if not math.isfinite(age) or not 0 <= age <= cfg.max_state_age_s:
            raise ValueError(
                "home requires fresh joint feedback with a valid source timestamp"
            )
        return sample

    try:
        if "timed_trajectory" not in body.info.capabilities or not isinstance(
            body, TimedTrajectoryControl
        ):
            raise ValueError("home requires a local timed_trajectory embodiment")
        if cancelled():
            yield iter(())
            return
        sample = body.reset(
            Scene(
                "single_franka_" + operation,
                "Return the left arm to its recorded home position."
                if operation == "home"
                else "Prepare the measured hand pose while holding the arm.",
            )
        )
        log({"event": "reset", "observation": observation_data(sample)})

        def records():
            if cancelled():
                return
            sample = observe()
            initial = np.asarray(sample.state["joint_pos"], dtype=float).copy()
            target = home.body_target(body.info.action_space, current=initial)
            plan = home_plan(
                initial, home, body.info.action_space, control_hz=cfg.control_hz
            )
            trajectory = _model_trajectory(body, plan)
            print(f"{label} 当前关节角(rad): {initial.tolist()}", flush=True)
            print(
                f"{label} 目标关节角(rad): {target.tolist()}；时长 {home.duration_s:g}s",
                flush=True,
            )
            log(
                {
                    "event": operation + "_started",
                    "initial_position_rad": initial,
                    "target_position_rad": target,
                    "duration_s": home.duration_s,
                    "tolerance_rad": home.tolerance_rad,
                    "velocity_tolerance_rad_s": 0.02,
                    "settle_timeout_s": home.timeout_s,
                    "joints": trajectory.joints,
                    "positions": trajectory.positions,
                    "time_from_start_s": trajectory.times + plan.lead_time_s,
                }
            )
            if cancelled():
                return
            session = body.begin_trajectory_control()
            scales = {c.model_joint: abs(c.scale) for c in body.model.state_coordinates}
            completion = TrajectoryCompletion(
                position_tolerance=tuple(
                    home.tolerance_rad * scales[name] for name in trajectory.joints
                ),
                velocity_tolerance=tuple(
                    0.02 * scales[name] for name in trajectory.joints
                ),
                timeout_s=home.timeout_s,
            )
            submitted = body.submit_trajectory(
                session,
                trajectory,
                start_delay_s=plan.lead_time_s,
                completion=completion,
            )
            log(
                {
                    "event": "trajectory_submitted",
                    "operation": operation,
                    **asdict(submitted),
                }
            )
            deadline = submitted.submitted_at_s + plan.duration_s + home.timeout_s
            completed_source_time = None
            last_phase = None
            index = 0
            while not cancelled():
                status = body.trajectory_status(session)
                if status is None or status.submission_id != submitted.submission_id:
                    raise RuntimeError(
                        "home trajectory submission identity changed unexpectedly"
                    )
                if status.phase != last_phase:
                    log(
                        {
                            "event": "trajectory_status",
                            "operation": operation,
                            **asdict(status),
                        }
                    )
                    last_phase = status.phase
                if status.phase in ("unknown", "rejected", "failed", "cancelled"):
                    raise RuntimeError(
                        f"home trajectory {status.phase}: {status.detail}"
                    )
                now = time.monotonic()
                if (
                    status.phase == "submitted"
                    and now - submitted.submitted_at_s > home.send_timeout_s
                ):
                    log(
                        {
                            "event": "trajectory_status",
                            **asdict(submitted),
                            "phase": "unknown",
                            "detail": "home goal acceptance timed out",
                        }
                    )
                    raise TimeoutError("home goal acceptance timed out")
                body.renew_control_lease(session)
                if status.phase == "succeeded" and completed_source_time is None:
                    completed_source_time = body.clock.now_ns() / 1e9
                sample = observe()
                measured = np.asarray(sample.state["joint_pos"], dtype=float)
                residual = float(np.max(np.abs(measured - target)))
                moved = float(np.max(np.abs(measured - initial)))
                if (
                    completed_source_time is not None
                    and sample.state_time > completed_source_time
                    and residual <= home.tolerance_rad
                ):
                    print(
                        f"{label} 到位：实测移动量 {moved:.6f} rad；残差 {residual:.6f} rad",
                        flush=True,
                    )
                    yield {
                        "event": operation + "_result",
                        "reached": True,
                        "submission_id": submitted.submission_id,
                        "max_moved_rad": moved,
                        "max_residual_rad": residual,
                        "target_position_rad": target,
                        "observation": observation_data(sample),
                    }
                    return
                if now > deadline:
                    raise TimeoutError(
                        f"home did not reach the target with fresh feedback: residual={residual:.6f} rad, moved={moved:.6f} rad, limit={home.tolerance_rad:.6f} rad, goal={status.phase}"
                    )
                yield {
                    "event": operation + "_progress",
                    "env_step": index,
                    "submission_id": submitted.submission_id,
                    "max_residual_rad": residual,
                    "max_moved_rad": moved,
                    "observation": observation_data(sample),
                }
                index += 1
                time.sleep(1 / cfg.control_hz)

        yield records()
    finally:
        _stop_body(body)


@contextmanager
def _trajectory_episode(body, make_policy, scene, *, max_steps, flush_inferences):
    import numpy as np
    from lia_policies.pi05_single_franka.rtc import RtcController
    from lia_robots.core.trajectory_execution import TimedTrajectoryControl
    from lia_workbench.integrations.inspect import observation_data

    policy = None
    try:
        if "timed_trajectory" not in body.info.capabilities or not isinstance(
            body, TimedTrajectoryControl
        ):
            raise ValueError("embodiment does not declare timed_trajectory support")
        policy = make_policy(body)
        policy.reset(scene)
        if cancelled():
            yield iter(())
            return
        observation = body.reset(scene)
        log({"event": "reset", "observation": observation_data(observation)})

        def records():
            if cancelled():
                return
            session = body.begin_trajectory_control()
            cfg = policy.settings
            scheduler = RtcController(
                cfg,
                body.info.action_space,
                started_at=time.monotonic(),
                align_source_time=getattr(cfg, "align_source_time", False),
            )
            reference = None
            prefix_client = getattr(policy, "client", None)
            if getattr(prefix_client, "rtc_prefix_enabled", False):
                from lia_policies.pi05_single_franka.guidance import RtcReference

                reference = RtcReference(
                    cfg, body.info.action_space.semantics.dim_labels
                )
                prefix_client.context_provider = (
                    lambda receipt, budget: reference.context(
                        receipt,
                        source_now=body.clock.now_ns() / 1e9,
                        monotonic_now=time.monotonic(),
                        inference_budget_s=budget,
                    )
                )
            deadline = time.monotonic()
            pending = None
            pending_reference = None
            request_pending = False
            active_id = last_status = None
            for index in range(max_steps):
                if cancelled():
                    return
                status = body.trajectory_status(session)
                if status is not None:
                    key = status.submission_id, status.phase
                    if key != last_status:
                        log({"event": "trajectory_status", **asdict(status)})
                        last_status = key
                    if status.phase in ("unknown", "rejected", "failed", "cancelled"):
                        raise RuntimeError(
                            f"trajectory {status.phase}: {status.detail}"
                        )
                body.renew_control_lease(session)
                observation = body.get_observation()
                if reference is None:
                    policy.submit_observation(observation)
                now = time.monotonic()
                current = np.asarray(observation.state["joint_pos"], dtype=float)
                scheduler.check(current, now)
                if pending is not None:
                    plan, submitted = pending
                    if (
                        status is None
                        or status.submission_id != submitted.submission_id
                    ):
                        raise RuntimeError(
                            "trajectory submission identity changed unexpectedly"
                        )
                    if status.phase in ("accepted", "succeeded"):
                        scheduler.commit(plan, submitted.submitted_at_s)
                        if reference is not None:
                            reference.commit(
                                plan,
                                *pending_reference,
                                scheduler.sent_at,
                            )
                            pending_reference = None
                        active_id, pending = submitted.submission_id, None
                    elif now - submitted.submitted_at_s > cfg.send_timeout_s:
                        log(
                            {
                                "event": "trajectory_status",
                                **asdict(submitted),
                                "phase": "unknown",
                                "detail": "goal acceptance timed out",
                            }
                        )
                        raise TimeoutError("trajectory goal acceptance timed out")
                if (
                    reference is not None
                    and pending is None
                    and not request_pending
                    and scheduler.due(now + prefix_client.inference_budget_s)
                ):
                    request_pending = policy.submit_observation(observation)
                if pending is None and scheduler.due(now):
                    ready = policy.take_ready()
                    if ready is not None:
                        request_pending = False
                        plan, rejection = scheduler.prepare(ready, current, now)
                        if rejection is not None:
                            log({"event": "pi05_trajectory", **rejection})
                        else:
                            trajectory = _model_trajectory(body, plan)
                            log(
                                {
                                    "event": "trajectory_submission_started",
                                    **plan.metadata,
                                    "joints": trajectory.joints,
                                    "positions": trajectory.positions,
                                    "time_from_start_s": trajectory.times
                                    + plan.lead_time_s,
                                }
                            )
                            if cancelled():
                                return
                            try:
                                submitted = body.submit_trajectory(
                                    session,
                                    trajectory,
                                    start_delay_s=plan.lead_time_s,
                                    start_at_s=plan.start_at_s,
                                )
                            except Exception as error:
                                log(
                                    {
                                        "event": "trajectory_submission_failed",
                                        **plan.metadata,
                                        "error": str(error),
                                    }
                                )
                                raise
                            pending = plan, submitted
                            if reference is not None:
                                pending_reference = ready[:2]
                            log(
                                {
                                    "event": "trajectory_submitted",
                                    "replaces_submission_id": active_id,
                                    **plan.metadata,
                                    **asdict(submitted),
                                }
                            )
                scheduler.check_waiting(now)
                flush_inferences()
                yield {
                    "event": "step",
                    "execution_mode": "timed_trajectory",
                    "env_step": index,
                    "observation": observation_data(observation),
                    "active_submission_id": active_id,
                    "pending_submission_id": None
                    if pending is None
                    else pending[1].submission_id,
                    "trajectory_reference": None
                    if scheduler.active is None
                    else scheduler.active.reference(now - scheduler.sent_at),
                }
                deadline += 1 / cfg.control_hz
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
            yield {
                "event": "episode_end",
                "steps": max_steps,
                "truncated": True,
                "termination_reason": "max_steps",
            }

        yield records()
    finally:
        try:
            _stop_body(body)
        finally:
            if policy is not None:
                policy.close()


@contextmanager
def experiment(config):
    from inspect_robots.scene import Scene
    from lia_policies.pi05_single_franka import (
        Pi05SingleFrankaPolicy,
        SingleFrankaConfig,
    )
    from lia_policies.pi05_single_franka.transport import SingleFrankaClient
    from lia_robots.robots.franka_single import (
        FrankaObservationSource,
        config as body_config,
        franka_single,
    )
    from lia_workbench.integrations.inspect import episode, observation_data

    options = settings(config)
    mode, path = options["mode"], options["robot_config"]
    if type(options.get("recover_hand", False)) is not bool:
        raise ValueError("recover_hand must be boolean")
    if options.get("recover_hand") and (
        mode != "run" or options.get("robot_profile") != "left_fr3_sharpa_position_v2"
    ):
        raise ValueError("hand recovery requires the Sharpa run profile")
    if options.get("robot_profile") == "left_fr3_sharpa_position_v2":
        from lia_policies.pi05_single_franka.sharpa_transport import (
            SharpaPrefixClient as SingleFrankaClient,
        )
        from lia_policies.pi05_single_franka.sharpa import (
            SharpaConfig as SingleFrankaConfig,
        )
        from lia_robots.robots.franka_single_sharpa import (
            SharpaObservationSource as FrankaObservationSource,
            config as body_config,
            franka_single_sharpa as franka_single,
        )
    backend_options = {
        key: options[key] for key in ("arm_backend", "teleop_backend") if key in options
    }
    cfg = body_config(path, **backend_options)
    if (
        mode == "prepare_hand"
        and options.get("robot_profile") != "left_fr3_sharpa_position_v2"
    ):
        raise ValueError("prepare_hand requires the checkpoint-bound Sharpa profile")
    if mode == "home":
        from lia_policies.pi05_single_franka.home import HomeConfig

        home = HomeConfig.from_file(
            options.get(
                "home_file",
                Path(__file__).parent
                / "expo-ft"
                / (
                    "recorded_left_sharpa_home.json"
                    if options.get("robot_profile") == "left_fr3_sharpa_position_v2"
                    else "recorded_left_home.json"
                ),
            ),
            **{
                name: options["home_" + name]
                for name in ("duration_s", "tolerance_rad", "timeout_s")
                if "home_" + name in options
            },
        )
        if options.get("robot_profile") == "left_fr3_sharpa_position_v2":
            from lia_robots.robots.franka_single_sharpa import franka_single_sharpa_arm

            body = franka_single_sharpa_arm(path, **backend_options)
        else:
            body = franka_single(path, with_cameras=False, **backend_options)
        with ExitStack() as resources:
            resources.callback(body.close)
            log(
                {
                    "event": "experiment_setup",
                    "mode": "home",
                    "body_config": asdict(cfg),
                    "home_config": asdict(home),
                    "camera_observation": False,
                    "controlled_joints": body.info.action_space.semantics.dim_labels,
                }
            )
            with _home_episode(body, cfg, home) as records:
                yield records
        return
    policy_cfg = SingleFrankaConfig(**options["policy"])
    if cfg.control_hz != policy_cfg.control_hz:
        raise ValueError("body and Policy must share the model deployment rate")
    body_options = dict(backend_options)
    if options.get("recover_hand"):
        body_options["recover_hand"] = True
    body = franka_single(path, **body_options)
    inference_events = Queue(maxsize=8)

    def inference(event):
        try:
            inference_events.put_nowait(event)
        except Full as error:
            raise RuntimeError("pi0.5 inference recording buffer exhausted") from error

    def flush_inferences():
        while True:
            try:
                event = inference_events.get_nowait()
            except Empty:
                return
            log(event)

    with ExitStack() as resources:
        resources.callback(body.close)
        client = policy = None
        if mode != "probe":
            client = SingleFrankaClient(
                options.get("policy_uri", "ws://127.0.0.1:8000"),
                timeout_s=options.get("inference_timeout_s", 35.0),
            )
            resources.callback(client.close)
        log(
            {
                "event": "experiment_setup",
                "mode": mode,
                "execution_mode": options["execution_mode"],
                "body_config": asdict(cfg),
                "policy_config": asdict(policy_cfg),
                "hand_recovery_requested": options.get("recover_hand", False),
            }
        )
        if mode == "prepare_hand":
            from lia_policies.pi05_single_franka.sharpa import hand_preparation

            with FrankaObservationSource(cfg, policy_cfg.prompt) as source:
                preparation_policy = Pi05SingleFrankaPolicy(
                    body.info,
                    client=client,
                    config=policy_cfg,
                    source_now=lambda: source.clock.now_ns() / 1e9,
                    on_inference=inference,
                    cancelled=cancelled,
                )
                resources.callback(preparation_policy.close)
                observation = _wait_observation(source, cfg.startup_timeout_s)
                actions = preparation_policy.infer_chunk(observation)
                observation = source.get_observation()
                motion = hand_preparation(
                    policy_cfg,
                    body.info.action_space,
                    observation.state["joint_pos"],
                    actions,
                )
                flush_inferences()
                with _home_episode(
                    body, cfg, motion, operation="hand_prepare", label="手姿准备"
                ) as records:
                    yield records
            return
        if mode != "run":
            source = resources.enter_context(
                FrankaObservationSource(cfg, policy_cfg.prompt)
            )
            if client is not None:
                policy = Pi05SingleFrankaPolicy(
                    body.info,
                    client=client,
                    config=policy_cfg,
                    source_now=lambda: source.clock.now_ns() / 1e9,
                    on_inference=inference,
                    cancelled=cancelled,
                )
                resources.callback(policy.close)

            def read_records():
                for index in range(options["max_steps"]):
                    if cancelled():
                        return
                    observation = _wait_observation(source, cfg.startup_timeout_s)
                    data = {
                        "event": "probe" if policy is None else "dry_run",
                        "env_step": index,
                        "observation": observation_data(observation),
                    }
                    if policy is not None:
                        try:
                            data["model_actions"] = policy.infer_chunk(observation)
                        finally:
                            flush_inferences()
                    flush_inferences()
                    yield data
                    time.sleep(1 / cfg.control_hz)

            yield read_records()
            return

        def make_policy(body):
            return Pi05SingleFrankaPolicy(
                body.info,
                client=client,
                config=policy_cfg,
                source_now=lambda: body.clock.now_ns() / 1e9,
                on_inference=inference,
                cancelled=cancelled,
            )

        try:
            if options["execution_mode"] == "timed_trajectory":
                with _trajectory_episode(
                    body,
                    make_policy,
                    Scene("cap_v21", policy_cfg.prompt),
                    max_steps=options["max_steps"],
                    flush_inferences=flush_inferences,
                ) as records:
                    yield records
                return
            with episode(
                lambda: body,
                make_policy,
                Scene("cap_v21", policy_cfg.prompt),
                max_steps=options["max_steps"],
            ) as records:

                def run_records():
                    for record in records:
                        flush_inferences()
                        yield record

                yield run_records()
        finally:
            flush_inferences()

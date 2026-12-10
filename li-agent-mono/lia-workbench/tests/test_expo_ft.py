from dataclasses import replace
import hashlib
import json
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
from inspect_robots import (
    ActionSemantics,
    Box,
    CameraSpec,
    EmbodimentInfo,
    ObservationSpace,
    StateField,
    StateSpec,
)
from inspect_robots.types import Observation, StepResult

import lia_workbench as wb
from lia_workbench.experiments import pi05_single_franka as experiment_module
from lia_policies.pi05_single_franka.protocol import (
    JOINT_NAMES,
    PROMPT,
    SingleFrankaConfig,
)


@pytest.fixture
def deployment(monkeypatch):
    from lia_robots.robots import franka_single as robot_module
    from lia_policies.pi05_single_franka import transport

    events = []
    state = NS(
        cancelled=False,
        fail_step=False,
        fail_stop=False,
        fail_submission=False,
        phase="accepted",
        q=np.array([0.0, 0.5, -0.5, -1.5, -1.0, 2.5, 1.5]),
        freeze_motion=False,
        freeze_feedback=False,
        body_options=[],
        completions=[],
    )
    cfg = SingleFrankaConfig("test://7499")
    info = EmbodimentInfo(
        "left",
        Box(
            (7,),
            np.full(7, -4.0),
            np.full(7, 5.0),
            ActionSemantics("joint_pos", dim_labels=JOINT_NAMES, max_step=(0.05,) * 7),
        ),
        ObservationSpace(
            cameras=(CameraSpec("cam0", 10, 16, 3), CameraSpec("cam1", 6, 8, 3)),
            state=StateSpec((StateField("joint_pos", (7,), "rad"),)),
        ),
        control_hz=20.0,
        capabilities=frozenset({"timed_trajectory"}),
    )

    def sample(dynamic=False):
        stamp = time.monotonic() if dynamic else 10.0
        return Observation(
            images={
                "cam0": np.zeros((10, 16, 3), dtype=np.uint8),
                "cam1": np.zeros((6, 8, 3), dtype=np.uint8),
            },
            state={"joint_pos": state.q.copy()},
            instruction=PROMPT,
            state_time=stamp,
            image_times={"cam0": stamp, "cam1": stamp},
        )

    class Body:
        clock = NS(now_ns=lambda: 10_000_000_000)

        def __init__(self, *, home=False):
            from lia_robots.core.embodiment import Model

            self.info = info
            self.home, self.frozen_sample = home, None
            if home:
                self.clock = NS(now_ns=time.monotonic_ns)
            self.model = Model(
                '<robot name="test">'
                + "".join(
                    f'<joint name="{name}" type="revolute"/>' for name in JOINT_NAMES
                )
                + "</robot>",
                (),
            )
            self.submission = None

        def reset(self, scene, seed=None):
            events.append("reset")
            return sample(self.home)

        def step(self, action):
            time.sleep(0.005)
            events.append("step")
            if state.fail_step:
                raise RuntimeError("device rejected command")
            return StepResult(sample())

        def get_observation(self):
            return self.frozen_sample or sample(self.home)

        def begin_trajectory_control(self):
            events.append("begin_trajectory")
            return "session"

        def renew_control_lease(self, session):
            events.append("renew")

        def trajectory_status(self, session):
            if self.submission is None:
                return None
            return replace(
                self.submission,
                phase=state.phase,
                accepted_at_s=time.monotonic() if state.phase != "submitted" else None,
            )

        def submit_trajectory(
            self,
            session,
            trajectory,
            *,
            start_delay_s,
            start_at_s=None,
            completion=None,
        ):
            from lia_robots.core.trajectory_execution import TrajectoryStatus

            if start_delay_s == 0 and start_at_s is None:
                raise ValueError("zero delay requires a fixed trajectory origin")
            events.append(("trajectory", trajectory, start_delay_s, start_at_s))
            state.completions.append(completion)
            if state.fail_submission:
                raise ValueError("timed trajectory exceeds max_velocity")
            self.submission = TrajectoryStatus(
                "submission", "submitted", time.monotonic()
            )
            if self.home:
                if not state.freeze_motion:
                    state.q = trajectory.positions[-1].copy()
                if state.freeze_feedback:
                    self.frozen_sample = sample(True)
            return self.submission

        def stop(self):
            events.append("stop")
            if state.fail_stop:
                raise RuntimeError("stop unconfirmed")

        def close(self):
            events.append("body_closed")

    class Source:
        clock = Body.clock

        def __init__(self, *args):
            pass

        def __enter__(self):
            events.append("source_open")
            return self

        def get_observation(self):
            return sample()

        def __exit__(self, *args):
            events.append("source_closed")

    class Client:
        def __init__(self, *args, **kwargs):
            events.append("client_open")

        def get_server_metadata(self):
            return {
                "contract": {
                    "contract_version": 2,
                    "config": cfg.config_name,
                    "checkpoint": cfg.checkpoint_ref,
                    "asset_id": cfg.asset_id,
                    "physical_action_dim": 7,
                    "action_dim": 32,
                    "action_horizon": 50,
                    "pi05": True,
                    "discrete_state_input": True,
                    "prompt_source": "dataset.meta/tasks.jsonl",
                    "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                }
            }

        def infer(self, request):
            events.append("infer")
            return {"actions": np.tile(sample().state["joint_pos"], (50, 1))}

        def reset(self):
            pass

        def close(self):
            events.append("client_closed")

    def make_body(*args, **kwargs):
        state.body_options.append(kwargs)
        return Body(home=kwargs.get("with_cameras") is False)

    monkeypatch.setattr(robot_module, "franka_single", make_body)
    monkeypatch.setattr(
        robot_module,
        "config",
        lambda *a, **k: robot_module.SingleFrankaConfig(
            robot_id="test", control_hz=20.0
        ),
    )
    monkeypatch.setattr(robot_module, "FrankaObservationSource", Source)
    monkeypatch.setattr(transport, "SingleFrankaClient", Client)
    monkeypatch.setattr(wb, "log", events.append)
    monkeypatch.setattr(experiment_module, "log", events.append)
    monkeypatch.setattr(experiment_module, "cancelled", lambda: state.cancelled)
    monkeypatch.setattr("lia_workbench.execution.cancelled", lambda: state.cancelled)
    return (
        events,
        state,
        {
            "robot_config": "test.yaml",
            "policy": {"checkpoint_ref": "test://7499"},
            "max_steps": 2,
        },
    )


@pytest.mark.parametrize("mode", ["probe", "dry_run"])
def test_readonly_modes_record_observations_and_never_reset_step_or_stop(
    deployment, mode
):
    events, state, config = deployment
    with experiment_module.experiment({**config, "mode": mode}) as records:
        result = list(records)
    assert len(result) == 2 and all(r["event"] == mode for r in result)
    assert "reset" not in events and "step" not in events and "stop" not in events
    assert ("infer" in events) == (mode == "dry_run")
    assert "source_closed" in events and "body_closed" in events


def test_run_records_steps_and_stops_before_releasing_client(deployment):
    events, state, config = deployment
    with experiment_module.experiment({**config, "mode": "run"}) as records:
        result = list(records)
    assert len([r for r in result if r["event"] == "step"]) == 2
    assert events.index("stop") < events.index("client_closed")
    assert any(
        isinstance(e, dict) and e.get("event") == "stop" and e["confirmed"] is True
        for e in events
    )


def test_async_inference_events_are_recorded_only_on_execution_thread(
    deployment, monkeypatch
):
    events, state, config = deployment
    owner = threading.get_ident()
    inference_events = []

    def record(event):
        assert threading.get_ident() == owner
        if event.get("event") == "pi05_inference":
            inference_events.append(event)

    monkeypatch.setattr(experiment_module, "log", record)
    monkeypatch.setattr(wb, "log", record)
    with experiment_module.experiment(
        {**config, "mode": "run", "max_steps": 20}
    ) as records:
        list(records)
    assert any(e["status"] == "succeeded" for e in inference_events)


@pytest.mark.parametrize("failure", ["fail_step", "fail_stop"])
def test_failure_still_closes_resources_and_reports_stop_separately(
    deployment, failure
):
    events, state, config = deployment
    setattr(state, failure, True)
    with pytest.raises(RuntimeError):
        with experiment_module.experiment({**config, "mode": "run"}) as records:
            list(records)
    assert "stop" in events and "client_closed" in events and "body_closed" in events
    if failure == "fail_stop":
        assert any(
            isinstance(e, dict) and e.get("event") == "stop" and e["confirmed"] is False
            for e in events
        )


def test_cancelled_readonly_experiment_submits_no_inference(deployment):
    events, state, config = deployment
    state.cancelled = True
    with experiment_module.experiment({**config, "mode": "dry_run"}) as records:
        assert list(records) == []
    assert "infer" not in events


def test_config_file_overrides_do_not_accidentally_enable_motion(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"robot_config": "left.yaml", "mode": "probe"}))
    assert experiment_module.settings({"config_file": str(path)})["mode"] == "probe"
    assert (
        experiment_module.settings({"config_file": str(path), "mode": "run"})[
            "max_steps"
        ]
        == 2400
    )


def test_timed_mode_submits_whole_chunk_and_records_acceptance(deployment):
    events, state, config = deployment
    with experiment_module.experiment(
        {**config, "mode": "run", "execution_mode": "timed_trajectory", "max_steps": 8}
    ) as records:
        result = list(records)
    trajectories = [e for e in events if isinstance(e, tuple) and e[0] == "trajectory"]
    assert len(trajectories) == 1
    assert len(trajectories[0][1].positions) == 49
    assert trajectories[0][1].velocities is not None
    assert trajectories[0][1].velocities.shape == trajectories[0][1].positions.shape
    np.testing.assert_allclose(trajectories[0][1].velocities[-1], 0.0)
    assert trajectories[0][2] == 0.02
    assert trajectories[0][3] is None
    assert events.count("renew") == 8
    assert "step" not in events
    assert len([r for r in result if r["event"] == "step"]) == 8
    assert any(
        isinstance(e, dict)
        and e.get("event") == "trajectory_status"
        and e["phase"] == "accepted"
        for e in events
    )
    assert events.index("stop") < events.index("client_closed")


def test_source_aligned_deployment_preserves_zero_delay_and_fixed_origin(
    deployment, monkeypatch
):
    events, state, config = deployment
    monkeypatch.setattr(SingleFrankaConfig, "align_source_time", True, raising=False)
    config["policy"].update(
        speed_scale=1.0,
        execute_steps=8,
        min_keep_steps=8,
        handoff_blend_steps=4,
        lead_time_s=0.05,
    )
    with experiment_module.experiment(
        {**config, "mode": "run", "execution_mode": "timed_trajectory", "max_steps": 8}
    ) as records:
        list(records)
    trajectories = [e for e in events if isinstance(e, tuple) and e[0] == "trajectory"]
    assert trajectories
    starts = [
        e
        for e in events
        if isinstance(e, dict) and e.get("event") == "trajectory_submission_started"
    ]
    for (_, trajectory, delay, origin), started in zip(
        trajectories, starts, strict=True
    ):
        assert delay == 0.0
        assert np.isfinite(origin)
        assert origin == started["trajectory_start_at_monotonic_s"]
        assert trajectory.times[0] == 0.0
        assert trajectory.times[1] == 0.05
        assert trajectory.velocities is not None
    assert events.index("stop") < events.index("client_closed")


def test_prefix_deployment_requests_once_per_accepted_reference(
    deployment, monkeypatch
):
    from lia_policies.pi05_single_franka import transport
    from lia_robots.robots import franka_single as robot

    events, state, config = deployment
    contexts = []
    body_type = type(robot.franka_single())
    monkeypatch.setattr(body_type, "clock", NS(now_ns=time.monotonic_ns))
    original_observation = body_type.get_observation

    def fresh_observation(self):
        observation = original_observation(self)
        stamp = time.monotonic()
        return replace(
            observation, state_time=stamp, image_times={"cam0": stamp, "cam1": stamp}
        )

    monkeypatch.setattr(body_type, "get_observation", fresh_observation)
    monkeypatch.setattr(SingleFrankaConfig, "align_source_time", True, raising=False)
    monkeypatch.setattr(
        transport.SingleFrankaClient, "rtc_prefix_enabled", True, raising=False
    )
    monkeypatch.setattr(
        transport.SingleFrankaClient, "inference_budget_s", 0.1, raising=False
    )

    def infer(self, request, receipt):
        context = self.context_provider(receipt, self.inference_budget_s)
        contexts.append(context)
        time.sleep(0.03)
        result = self.infer(request)
        result["rtc_prefix"] = dict(
            conditioned=context["has_previous"],
            prefix_length=context.get("delay_steps", 0),
            source_inference_id=context.get("source_inference_id"),
        )
        return result

    monkeypatch.setattr(
        transport.SingleFrankaClient, "infer_with_context", infer, raising=False
    )
    config["policy"].update(
        speed_scale=1.0,
        execute_steps=8,
        min_keep_steps=8,
        handoff_blend_steps=4,
        lead_time_s=0.05,
    )
    with experiment_module.experiment(
        {**config, "mode": "run", "execution_mode": "timed_trajectory", "max_steps": 24}
    ) as records:
        list(records)
    submitted = [
        e
        for e in events
        if isinstance(e, dict) and e.get("event") == "trajectory_submitted"
    ]
    assert 2 <= len(submitted) <= len(contexts) <= len(submitted) + 1
    assert not contexts[0]["has_previous"]
    assert all(c["has_previous"] for c in contexts[1:])
    for context, previous in zip(contexts[1:], submitted):
        assert context["source_inference_id"] == previous["inference_id"]
        assert context["reference_actions"].shape == (50, 7)
    assert events.count("renew") == 24
    assert events.index("stop") < events.index("client_closed")


@pytest.mark.parametrize(
    "phase", ["rejected", "failed", "cancelled", "unknown", "submitted"]
)
def test_timed_goal_failure_or_ack_timeout_stops_and_closes(deployment, phase):
    events, state, config = deployment
    state.phase = phase
    config["policy"]["send_timeout_s"] = 0.06
    with pytest.raises((RuntimeError, TimeoutError), match="trajectory"):
        with experiment_module.experiment(
            {
                **config,
                "mode": "run",
                "execution_mode": "timed_trajectory",
                "max_steps": 8,
            }
        ) as records:
            list(records)
    assert "stop" in events and "client_closed" in events and "body_closed" in events
    if phase == "submitted":
        assert any(
            isinstance(e, dict)
            and e.get("event") == "trajectory_status"
            and e["phase"] == "unknown"
            for e in events
        )


def test_timed_submission_failure_records_error_and_stops(deployment):
    events, state, config = deployment
    state.fail_submission = True
    with pytest.raises(ValueError, match="max_velocity"):
        with experiment_module.experiment(
            {
                **config,
                "mode": "run",
                "execution_mode": "timed_trajectory",
                "max_steps": 8,
            }
        ) as records:
            list(records)
    assert any(
        isinstance(e, dict) and e.get("event") == "trajectory_submission_failed"
        for e in events
    )
    assert events.index("stop") < events.index("client_closed")


def test_timed_setup_does_not_begin_lease_before_run(deployment):
    events, state, config = deployment
    with experiment_module.experiment(
        {**config, "mode": "run", "execution_mode": "timed_trajectory"}
    ):
        assert "reset" in events
        assert "begin_trajectory" not in events
    assert "stop" in events


def test_invalid_execution_mode_is_rejected_before_setup():
    with pytest.raises(ValueError, match="execution_mode"):
        experiment_module.settings({"execution_mode": "other"})


def test_timed_recording_failure_stops_before_resource_release(deployment, monkeypatch):
    events, state, config = deployment

    def record(event):
        events.append(event)
        if event.get("event") == "trajectory_submitted":
            raise RuntimeError("recording full")

    monkeypatch.setattr(experiment_module, "log", record)
    with pytest.raises(RuntimeError, match="recording full"):
        with experiment_module.experiment(
            {
                **config,
                "mode": "run",
                "execution_mode": "timed_trajectory",
                "max_steps": 8,
            }
        ) as records:
            list(records)
    assert events.index("stop") < events.index("client_closed")


def test_cancellation_before_trajectory_dispatch_never_sends_it(
    deployment, monkeypatch
):
    events, state, config = deployment

    def record(event):
        events.append(event)
        if event.get("event") == "trajectory_submission_started":
            state.cancelled = True

    monkeypatch.setattr(experiment_module, "log", record)
    with experiment_module.experiment(
        {**config, "mode": "run", "execution_mode": "timed_trajectory", "max_steps": 8}
    ) as records:
        list(records)
    assert not any(isinstance(e, tuple) and e[0] == "trajectory" for e in events)
    assert "stop" in events


def home_options(config, tmp_path, **options):
    target = np.array([0.01, 0.5, -0.5, -1.5, -1.0, 2.5, 1.5])
    path = tmp_path / "home.json"
    path.write_text(
        json.dumps(
            {
                "schema": "mix_drinks/drag_teaching_home/v1",
                "side": "left",
                "joint_position_rad": target.tolist(),
            }
        )
    )
    values = {
        **config,
        "mode": "home",
        "home_file": str(path),
        "home_duration_s": 0.05,
        "home_timeout_s": 0.08,
        "home_tolerance_rad": 0.001,
        **options,
    }
    values.pop("policy")
    return values


def test_bundled_home_preserves_reference_recorded_joint_degrees():
    from pathlib import Path
    from lia_policies.pi05_single_franka.home import HomeConfig

    cfg = HomeConfig.from_file(
        Path(experiment_module.__file__).parent / "expo-ft" / "recorded_left_home.json"
    )
    np.testing.assert_allclose(
        cfg.target, np.deg2rad([23, 28, -26, -122, -73, 133, 99]), atol=1e-12, rtol=0
    )


def test_sharpa_home_cli_uses_operator_target_without_checkpoint_or_devices(
    tmp_path, monkeypatch
):
    import importlib.util
    from pathlib import Path
    from lia_policies.pi05_single_franka.home import HomeConfig
    from lia_policies.pi05_single_franka.sharpa import SharpaConfig
    from lia_robots.robots import franka_single_sharpa as robot

    directory = Path(experiment_module.__file__).parent / "expo-ft"
    home = HomeConfig.from_file(directory / "recorded_left_sharpa_home.json")
    np.testing.assert_allclose(
        home.target,
        [
            0.077267677,
            0.638628066,
            -0.579041183,
            -1.976946950,
            0.110427767,
            2.317985058,
            1.204886079,
        ],
        atol=1e-12,
        rtol=0,
    )
    options = json.loads((directory / "config.sharpa15000.json").read_text())
    options["policy"] = {"checkpoint_ref": "/missing-checkpoint"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(options))
    spec = importlib.util.spec_from_file_location(
        "test_sharpa_home_deploy", directory / "deploy_sharpa.py"
    )
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    monkeypatch.setattr(
        SharpaConfig,
        "__post_init__",
        lambda *_: pytest.fail("home must not load model assets"),
    )
    monkeypatch.setattr(
        robot,
        "franka_single_sharpa",
        lambda *a, **k: pytest.fail("home must construct only the arm component"),
    )
    commands = []
    monkeypatch.setattr(deploy.os, "execv", lambda _, argv: commands.append(argv))
    deploy.main(["home", "--config", str(path)])
    argv = commands[0]
    params = dict(
        value.split("=", 1)
        for index, value in enumerate(argv)
        if argv[index - 1] == "--param"
    )
    assert json.loads(params["mode"]) == "home"
    assert json.loads(params["home_file"]) == str(
        directory / "recorded_left_sharpa_home.json"
    )
    with pytest.raises(SystemExit):
        deploy.main(["home", "--steps", "1"])


def test_home_uses_local_body_without_model_and_confirms_measured_target(
    deployment, tmp_path
):
    events, state, config = deployment
    state.phase = "succeeded"
    with experiment_module.experiment(home_options(config, tmp_path)) as records:
        result = list(records)
    assert any(r["event"] == "home_result" and r["reached"] for r in result)
    assert not any(e in events for e in ("client_open", "infer", "source_open", "step"))
    assert state.body_options == [{"with_cameras": False}]
    trajectories = [e for e in events if isinstance(e, tuple) and e[0] == "trajectory"]
    assert len(trajectories) == 1
    assert len(trajectories[0][1].positions) == 11
    completion = state.completions[0]
    assert completion.position_tolerance == (0.001,) * 7
    assert completion.velocity_tolerance == (0.02,) * 7
    assert completion.timeout_s == 0.08
    assert events.index("stop") < events.index("body_closed")


@pytest.mark.parametrize("phase", ["succeeded", "failed"])
def test_expo_preparation_reuses_body_for_home_and_waits_for_enter(
    deployment, tmp_path, monkeypatch, phase
):
    from lia_robots.robots import franka_single as robot_module
    from lia_workbench.experiments.expo_rollout import _prepare_episode

    events, state, config = deployment
    state.phase = phase
    options = home_options(config, tmp_path)
    body = robot_module.franka_single("test.yaml", with_cameras=False)
    cfg = robot_module.config("test.yaml")
    prompts = []

    def reply(prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            assert "begin_trajectory" not in events
            return "h"
        assert any(isinstance(e, dict) and e.get("reached") for e in events)
        assert events[-1] == {"event": "stop", "confirmed": True}
        assert "body_closed" not in events
        return ""

    monkeypatch.setattr("builtins.input", reply)
    if phase == "failed":
        with pytest.raises(RuntimeError, match="home trajectory failed"):
            _prepare_episode(body, cfg, options, "jev", events.append)
        assert len(prompts) == 1
    else:
        _prepare_episode(body, cfg, options, "jev", events.append)
        assert len(prompts) == 2
    assert "stop" in events and "body_closed" not in events
    assert "client_open" not in events and "infer" not in events


@pytest.mark.parametrize("failure", ["freeze_motion", "freeze_feedback"])
def test_home_does_not_trust_success_without_fresh_feedback(
    deployment, tmp_path, failure
):
    events, state, config = deployment
    state.phase = "succeeded"
    setattr(state, failure, True)
    with pytest.raises(TimeoutError, match="fresh feedback"):
        with experiment_module.experiment(home_options(config, tmp_path)) as records:
            list(records)
    assert "stop" in events and "body_closed" in events
    assert not any(
        isinstance(e, dict) and e.get("event") == "home_result" for e in events
    )


@pytest.mark.parametrize("phase", ["rejected", "failed", "cancelled", "unknown"])
def test_home_goal_failures_stop_and_release_body(deployment, tmp_path, phase):
    events, state, config = deployment
    state.phase = phase
    with pytest.raises(RuntimeError, match="home trajectory"):
        with experiment_module.experiment(home_options(config, tmp_path)) as records:
            list(records)
    assert "stop" in events and "body_closed" in events


def test_home_cancel_during_setup_never_submits_trajectory(deployment, tmp_path):
    events, state, config = deployment
    with experiment_module.experiment(home_options(config, tmp_path)) as records:
        state.cancelled = True
        assert list(records) == []
    assert "begin_trajectory" not in events
    assert "stop" in events


def test_home_incomplete_goal_times_out_even_if_measured_at_target(
    deployment, tmp_path
):
    events, state, config = deployment
    state.phase = "accepted"
    with pytest.raises(TimeoutError, match="goal=accepted"):
        with experiment_module.experiment(home_options(config, tmp_path)) as records:
            list(records)
    assert "stop" in events


@pytest.mark.parametrize("backend", [None, "streaming_impedance"])
def test_home_cli_inherits_current_python_and_skips_checkpoint_preflight(
    deployment, tmp_path, monkeypatch, backend
):
    import importlib.util
    from pathlib import Path
    import sys
    from lia_policies.pi05_single_franka import preflight

    events, state, config = deployment
    home_config = home_options(config, tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(home_config))
    path = Path(experiment_module.__file__).parent / "expo-ft" / "deploy.py"
    spec = importlib.util.spec_from_file_location("test_home_deploy", path)
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    commands = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        preflight,
        "check_assets",
        lambda *a: pytest.fail("home must not check model assets"),
    )
    monkeypatch.setattr(
        deploy.os, "execv", lambda executable, argv: commands.append((executable, argv))
    )
    deploy.main(
        ["home", "--config", str(config_path), "--home-duration", "8"]
        + (["--arm-backend", backend] if backend else [])
    )
    executable, argv = commands[0]
    assert executable == sys.executable == argv[0]
    assert argv[1:4] == ["-m", "lia_workbench.cli", "run"]
    params = dict(
        value.split("=", 1)
        for index, value in enumerate(argv)
        if index > 0 and argv[index - 1] == "--param"
    )
    assert json.loads(params["mode"]) == "home"
    assert json.loads(params["home_duration_s"]) == 8.0
    assert state.body_options == [
        {"with_cameras": False, **({"arm_backend": backend} if backend else {})}
    ]
    if backend:
        assert json.loads(params["arm_backend"]) == backend
    assert "reset" not in events and "client_open" not in events
    with pytest.raises(SystemExit):
        deploy.main(["home", "--steps", "1"])


def test_prepared_cubic_and_replay_match_model_trajectory_at_subsample_times(
    deployment,
):
    from lia_policies.pi05_single_franka.rtc import TimedPlan

    _, _, _ = deployment
    from lia_robots.robots.franka_single import franka_single

    body = franka_single()
    q = body.get_observation().state["joint_pos"]
    plan = TimedPlan(
        np.array([0.0, 0.05, 0.1, 0.15]),
        np.array([q, q + 0.01, q + 0.015, q + 0.015]),
        0.0,
        {},
        np.array([np.zeros(7), np.full(7, 0.12), np.zeros(7), np.zeros(7)]),
        100.0,
    )
    trajectory = experiment_module._model_trajectory(body, plan)
    for t in np.linspace(0.0, 0.15, 151):
        position, velocity, _ = trajectory.sample(t)
        np.testing.assert_allclose(position, plan.reference(t), atol=1e-12)
        np.testing.assert_allclose(velocity, plan.velocity(t), atol=1e-12)

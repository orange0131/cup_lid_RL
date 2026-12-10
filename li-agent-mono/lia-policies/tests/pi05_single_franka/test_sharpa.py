from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from inspect_robots.types import Observation

from lia_policies.pi05_single_franka.client import Pi05SingleFrankaPolicy
from lia_policies.pi05_single_franka.rtc import RtcController
from lia_policies.pi05_single_franka.sharpa import SharpaConfig
from lia_robots.robots.devices import sharpa
from lia_robots.robots.franka_single_sharpa import franka_single_sharpa


@pytest.fixture
def cfg(tmp_path):
    joints = [f"left_fr3_joint{i}" for i in range(1, 8)] + list(sharpa("left").joints)
    spec = dict(
        action_supervision=dict(delta_mask=[True] * 7 + [False] * 22),
        source_protocol=dict(baseline_metadata=dict(fullft=dict(joint_names=joints))),
    )
    plan = dict(
        module="company_tasks.pi05.cup_sharpa.baseline.cup_sharpa_fullft_v2",
        config_name="sharpa-test",
        values=dict(
            action_horizon=50,
            rtc_max_delay=10,
            asset_id="norm",
            action_semantics="delta",
        ),
        vectors=dict(
            fps=30, state_indices={"58": list(range(7)) + list(range(14, 36))}
        ),
        config=dict(
            runtime=dict(task_spec=spec),
            dataset=dict(inspection=dict(facts=dict(prompts=["new task"]))),
        ),
    )
    (tmp_path / "deployment_identity.json").write_text(
        json.dumps({"run_metadata": {"pi05-plan.json": plan}})
    )
    directory = tmp_path / "assets/norm"
    directory.mkdir(parents=True)
    q = np.r_[np.array([0, -0.5, 0, -1.8, 0, 1.2, 0]), np.zeros(22)]
    (directory / "norm_stats.json").write_text(
        json.dumps(
            {
                "norm_stats": {
                    "state": dict(q01=(q - 0.1).tolist(), q99=(q + 0.1).tolist())
                }
            }
        )
    )
    return SharpaConfig(
        checkpoint_ref=str(tmp_path),
        config_name="sharpa-test",
        asset_id="norm",
        prompt="new task",
        speed_scale=1,
        execute_steps=8,
        refill_ratio=0.8,
        handoff_blend_steps=4,
        min_keep_steps=8,
        lead_time_s=0.05,
    )


def metadata(cfg):
    from pathlib import Path

    root = Path(cfg.checkpoint_ref)
    return {
        "contract": dict(
            profile="left_fr3_sharpa_position_v2",
            checkpoint=str(root),
            config=cfg.config_name,
            asset_id=cfg.asset_id,
            physical_action_dim=29,
            model_action_dim=32,
            raw_state_dim=58,
            action_horizon=50,
            action_hz=30,
            joint_names=list(cfg.training_joints),
            joint_unit="rad",
            state_indices=list(range(7)) + list(range(14, 36)),
            wire_action_semantics="absolute",
            arm_delta_dimensions=list(range(7)),
            default_prompt=cfg.prompt,
            checkpoint_identity_sha256=hashlib.sha256(
                (root / "deployment_identity.json").read_bytes()
            ).hexdigest(),
            normalization_sha256=hashlib.sha256(
                (root / "assets/norm/norm_stats.json").read_bytes()
            ).hexdigest(),
        )
    }


def test_joint_mapping_preserves_measured_positions_and_ignores_unused_velocity_slots(
    cfg,
):
    positions = np.arange(29, dtype=np.float32)
    state = cfg.model_state(positions)
    np.testing.assert_array_equal(state[:7], positions[:7])
    np.testing.assert_array_equal(state[14:36], positions[7:])
    assert not state[7:14].any() and not state[36:].any()
    assert cfg.joint_names[0] == "left_fr3v2_joint1"
    cfg.validate_metadata(metadata(cfg))
    wrong = metadata(cfg)
    wrong["contract"]["action_hz"] = 20
    with pytest.raises(ValueError, match="contract mismatch"):
        cfg.validate_metadata(wrong)
    with pytest.raises(ValueError, match="30 Hz"):
        replace(cfg, control_hz=20)


def test_29d_model_chunk_runs_through_existing_asynchronous_policy_and_rtc(cfg):
    body = franka_single_sharpa(
        robot_id="test",
        device_id="fake-arm",
        hand_device_id="fake-hand",
        cameras={
            "cam0": dict(topic="/test/cam0", height=224, width=224),
            "cam1": dict(topic="/test/cam1", height=224, width=224),
        },
    )
    q = np.r_[np.array([0, -0.5, 0, -1.8, 0, 1.2, 0]), np.zeros(22)]
    observation = Observation(
        images={k: np.ones((224, 224, 3), np.uint8) for k in ("cam0", "cam1")},
        state={"joint_pos": q},
        instruction=cfg.prompt,
        state_time=10.0,
        image_times={"cam0": 10.0, "cam1": 10.0},
    )
    requests = []

    def infer(request):
        requests.append(request)
        return {"actions": np.tile(q + 0.001, (50, 1))}

    client = NS(
        get_server_metadata=lambda: metadata(cfg),
        infer=infer,
        reset=lambda: None,
        close=lambda: None,
    )
    policy = Pi05SingleFrankaPolicy(
        body.info, client=client, config=cfg, source_now=lambda: 10.0
    )
    try:
        actions = policy.infer_chunk(observation)
        assert requests[0]["observation/state"].shape == (58,) and actions.shape == (
            50,
            29,
        )
        scheduler = RtcController(
            cfg, body.info.action_space, started_at=10.0, align_source_time=True
        )
        receipt = dict(
            inference_id="test",
            source_state_time_s=10.0,
            source_image_times_s={"cam0": 10.0, "cam1": 10.0},
        )
        plan, details = scheduler.prepare((actions, receipt, 10.0), q, 10.01)
        assert plan is not None, details
        assert plan.positions.shape[1] == 29
        assert max(plan.peaks()[0]) <= 1 + 1e-9
        np.testing.assert_allclose(np.diff(plan.times)[-3:-1], np.full(2, 1 / 30))
        assert plan.metadata["fallback_brake_s"] == pytest.approx(4 / 30)
    finally:
        policy.close()
        body.close()


def test_sharpa_30hz_handoff_keeps_model_velocity_and_forwards_bounded_stop(cfg):
    from lia_workbench.experiments.pi05_single_franka import _model_trajectory

    body = franka_single_sharpa(
        robot_id="test", device_id="fake-arm", hand_device_id="fake-hand"
    )
    q = np.r_[np.array([0, -0.5, 0, -1.8, 0, 1.2, 0]), np.zeros(22)]
    scheduler = RtcController(
        cfg, body.info.action_space, started_at=10, align_source_time=True
    )
    actions = q + np.arange(1, 51)[:, None] / 30 * 0.01
    receipt = dict(
        inference_id="moving",
        source_state_time_s=10.0,
        source_image_times_s={"cam0": 10.0, "cam1": 10.0},
    )
    try:
        plan, rejection = scheduler.prepare(
            (actions, receipt, 10.0), q + 0.08 * 0.01, 10.08
        )
        assert rejection is None
        scheduler.commit(plan, 10.09)
        assert scheduler.refill_at_s == pytest.approx(10.08 + 8 / 30 * 0.8)
        end = plan.metadata["model_window_end_s"]
        assert end == pytest.approx(0.05 + 8 / 30)
        np.testing.assert_allclose(plan.velocity(end), 0.01)
        trajectory = _model_trajectory(body, plan)
        labels = body.info.action_space.semantics.dim_labels
        for t in (end - 1e-6, end, end + 0.03, plan.duration_s):
            positions, velocities, _ = trajectory.sample(t)
            values = body.model.state(dict(zip(labels, plan.reference(t), strict=True)))
            np.testing.assert_allclose(
                positions, [values[n] for n in trajectory.joints]
            )
            np.testing.assert_allclose(velocities, plan.velocity(t), atol=1e-9)
        np.testing.assert_allclose(trajectory.sample(plan.duration_s + 1)[1], 0.0)
        assert np.max(np.abs(trajectory.bounds(1))) <= 1.0 + 1e-9
    finally:
        body.close()


def test_existing_execution_parameters_are_preserved_in_new_profile():
    from pathlib import Path

    root = Path(__file__).parents[3] / "lia-workbench/lia_workbench/experiments/expo-ft"
    old = json.loads((root / "config.rtc5999.json").read_text())
    new = json.loads((root / "config.sharpa15000.json").read_text())
    changed = {"checkpoint_ref", "config_name", "asset_id", "prompt", "control_hz"}
    assert {k: v for k, v in old["policy"].items() if k not in changed} == {
        k: v for k, v in new["policy"].items() if k not in changed
    }
    assert old["arm_backend"] == new["arm_backend"] == "streaming_impedance"
    assert new["max_steps"] / new["policy"]["control_hz"] == old["episode_steps"] / 20


def test_run_cli_passes_explicit_hand_recovery_without_opening_devices(
    cfg, tmp_path, monkeypatch
):
    from contextlib import contextmanager
    from dataclasses import asdict
    import importlib.util
    from pathlib import Path

    from omegaconf import OmegaConf
    from lia_robots.robots import franka_single_sharpa as robot
    from lia_robots.robots.sharpa_hand import SharpaRecoveryHand
    from lia_policies.pi05_single_franka import sharpa_transport
    from lia_workbench.experiments import pi05_single_franka as experiment

    robot_file = tmp_path / "robot.yaml"
    OmegaConf.save(
        OmegaConf.structured(
            robot.config(
                robot_id="test",
                device_id="test-arm",
                hand_device_id="test-hand",
                left_arm=dict(max_velocity=1.0),
            )
        ),
        robot_file,
    )
    options_file = tmp_path / "config.json"
    options_file.write_text(
        json.dumps(
            dict(
                robot_config=str(robot_file),
                arm_backend="streaming_impedance",
                robot_profile="left_fr3_sharpa_position_v2",
                execution_mode="timed_trajectory",
                policy=asdict(cfg),
            )
        )
    )
    path = (
        Path(__file__).parents[3]
        / "lia-workbench/lia_workbench/experiments/expo-ft/deploy_sharpa.py"
    )
    spec = importlib.util.spec_from_file_location("test_sharpa_recovery_cli", path)
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    factory = robot.franka_single_sharpa
    bodies, commands = [], []

    def make(*args, **kwargs):
        body = factory(*args, **kwargs)
        bodies.append(body)
        return body

    monkeypatch.setattr(robot, "franka_single_sharpa", make)
    monkeypatch.setattr(deploy.os, "execv", lambda _, argv: commands.append(argv))
    deploy.main(["run", "--recover-hand", "--config", str(options_file)])
    assert isinstance(bodies[0]._groups[0].hand, SharpaRecoveryHand)
    assert bodies[0]._ros is None
    argv = commands[0]
    params = dict(
        value.split("=", 1) for i, value in enumerate(argv) if argv[i - 1] == "--param"
    )
    assert json.loads(params["recover_hand"]) is True
    assert json.loads(params["mode"]) == "run"
    events = []

    @contextmanager
    def execute(body, *args, **kwargs):
        assert isinstance(body._groups[0].hand, SharpaRecoveryHand)
        assert body.info.action_space.shape == (29,) and body._ros is None
        yield iter([dict(event="test_execution")])

    monkeypatch.setattr(experiment, "_trajectory_episode", execute)
    monkeypatch.setattr(experiment, "log", events.append)
    monkeypatch.setattr(
        sharpa_transport, "SharpaPrefixClient", lambda *a, **k: NS(close=lambda: None)
    )
    with experiment.experiment(
        {key: json.loads(value) for key, value in params.items()}
    ) as records:
        assert list(records) == [dict(event="test_execution")]
    assert events[0]["hand_recovery_requested"]
    with pytest.raises(SystemExit):
        deploy.main(["home", "--recover-hand"])


def test_hand_preparation_holds_arm_and_removes_initial_adaptive_bridge(cfg):
    from lia_policies.pi05_single_franka.home import home_plan
    from lia_policies.pi05_single_franka.sharpa import hand_preparation

    body = franka_single_sharpa(
        robot_id="test", device_id="fake-arm", hand_device_id="fake-hand"
    )
    current = np.r_[np.array([0, -0.5, 0, -1.8, 0, 1.2, 0]), np.zeros(22)]
    actions = np.tile(current, (50, 1))
    actions[:, cfg.joint_names.index("left_ring_MCP_AA")] = 0.28
    receipt = dict(
        inference_id="first",
        source_state_time_s=10.0,
        source_image_times_s={"cam0": 10.0, "cam1": 10.0},
    )
    scheduler = RtcController(
        cfg, body.info.action_space, started_at=10, align_source_time=True
    )
    try:
        plan, rejection = scheduler.prepare((actions, receipt, 10.0), current, 10.13)
        assert rejection is None and plan.metadata["adaptive_bridge"]
        assert plan.metadata["bridge_seconds"] > 8 / cfg.control_hz
        assert plan.peaks()[0].max() <= 1.0 + 1e-9
        motion = hand_preparation(cfg, body.info.action_space, current, actions)
        preparation = home_plan(current, motion, body.info.action_space, control_hz=30)
        assert motion.duration_s >= 1.0 and motion.joint_names == cfg.joint_names[7:]
        np.testing.assert_allclose(
            preparation.positions[:, :7],
            np.tile(current[:7], (len(preparation.times), 1)),
        )
        speed = (
            abs(np.diff(preparation.positions, axis=0))
            / np.diff(preparation.times)[:, None]
        )
        assert speed.max() <= 1.0
        plan, rejection = scheduler.prepare(
            (actions, receipt, 10.0), preparation.positions[-1], 10.13
        )
        assert plan is not None and rejection is None
        assert not plan.metadata["adaptive_bridge"]
        assert plan.peaks()[0].max() <= 1.0 + 1e-9
        invalid = actions.copy()
        invalid[:, 7:] = 100
        with pytest.raises(ValueError, match="training envelope"):
            hand_preparation(cfg, body.info.action_space, current, invalid)
    finally:
        body.close()


def test_preparation_keeps_observation_context_open_until_control_exits(
    cfg, monkeypatch
):
    from contextlib import contextmanager
    from lia_robots.robots import franka_single_sharpa as robot
    from lia_policies.pi05_single_franka import sharpa_transport
    from lia_workbench.experiments import pi05_single_franka as experiment

    robot_cfg = robot.config(
        robot_id="test",
        device_id="fake-arm",
        hand_device_id="fake-hand",
        cameras={
            key: dict(topic="/test/" + key, height=224, width=224)
            for key in ("cam0", "cam1")
        },
    )
    body = robot.franka_single_sharpa(
        robot_id="test",
        device_id="fake-arm",
        hand_device_id="fake-hand",
        cameras=robot_cfg.cameras,
    )
    current = np.r_[np.array([0, -0.5, 0, -1.8, 0, 1.2, 0]), np.zeros(22)]
    active = [False]

    class Source:
        clock = NS(now_ns=lambda: 10_000_000_000)

        def __init__(self, *args):
            pass

        def __enter__(self):
            active[0] = True
            return self

        def __exit__(self, *args):
            active[0] = False

        def get_observation(self):
            return Observation(
                images={
                    key: np.zeros((224, 224, 3), np.uint8) for key in ("cam0", "cam1")
                },
                state={"joint_pos": current.copy()},
                instruction=cfg.prompt,
                state_time=10.0,
                image_times={"cam0": 10.0, "cam1": 10.0},
            )

    @contextmanager
    def execute(received_body, body_cfg, motion, **kwargs):
        assert active[0] and received_body is body
        np.testing.assert_allclose(
            motion.body_target(body.info.action_space, current=current)[:7], current[:7]
        )
        yield iter([{"event": "hand_prepare_result", "reached": True}])
        assert active[0]

    monkeypatch.setattr(robot, "config", lambda *a, **k: robot_cfg)
    monkeypatch.setattr(robot, "franka_single_sharpa", lambda *a, **k: body)
    monkeypatch.setattr(robot, "SharpaObservationSource", Source)
    monkeypatch.setattr(
        sharpa_transport,
        "SharpaPrefixClient",
        lambda *a, **k: NS(
            get_server_metadata=lambda: metadata(cfg),
            infer=lambda _: dict(actions=np.tile(current, (50, 1))),
            close=lambda: None,
        ),
    )
    monkeypatch.setattr(experiment, "_home_episode", execute)
    monkeypatch.setattr(experiment, "log", lambda _: None)
    monkeypatch.setattr(experiment, "cancelled", lambda: False)
    from dataclasses import asdict

    with experiment.experiment(
        dict(
            mode="prepare_hand",
            robot_config="fake.yaml",
            robot_profile="left_fr3_sharpa_position_v2",
            policy=asdict(cfg),
        )
    ) as records:
        assert list(records)[0]["reached"]
    assert not active[0]

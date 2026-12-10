from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace as NS
import sys
import time

import numpy as np
import pytest
from inspect_robots import (
    ActionSemantics,
    Box,
    EmbodimentInfo,
    ObservationSpace,
    StateField,
    StateSpec,
)
from inspect_robots.types import Observation, StepResult

import lia_workbench as wb
from lia_workbench.experiments import lemon_cut
from lia_policies.lemon_cut import PolicyData, RecordedTrajectory, TrajectoryPoint


@dataclass
class Chain:
    name: str
    joints: tuple
    urdf_joints: tuple
    base: str
    tip: str


@dataclass
class Model:
    chains: tuple
    digest: str = "test-model"

    def state(self, values):
        return dict(values)


@dataclass
class RobotConfig:
    robot_type: str = "franka_lsharpa_rg20"
    robot_id: str = "test"
    control_hz: float = 30.0
    use_sim_time: bool = False


@pytest.fixture
def devices(monkeypatch):
    source = PolicyData.load()
    source.config["lemon"]["place_qpos"] = [0.0] * 7
    trajectory = RecordedTrajectory(
        source.trajectory.joint_names,
        tuple(TrajectoryPoint(i / 10, (0.001 * i,) * 14) for i in range(3)),
    )
    data = PolicyData(source.config, trajectory, trajectory)
    monkeypatch.setattr(PolicyData, "load", lambda *args, **kwargs: data)
    events, planners, observed_configs = [], [], []
    state = NS(
        cancelled=False,
        stop_error=False,
        fail_stage=None,
        gains_error=False,
        reset_error=False,
        simulated=False,
    )
    monkeypatch.setattr(lemon_cut, "cancelled", lambda: state.cancelled)
    monkeypatch.setattr("lia_workbench.execution.cancelled", lambda: state.cancelled)
    names = (
        *data.trajectory.joint_names,
        *data.config["hand_joint_names"]["sharpa"],
        *data.config["hand_joint_names"]["g20"],
    )
    chains = tuple(
        Chain(
            side + "_arm",
            tuple(names[i : i + 7]),
            tuple(names[i : i + 7]),
            side + "_base",
            side + "_fr3v2_link8",
        )
        for side, i in (("left", 0), ("right", 7))
    )

    class Body:
        def __init__(self):
            self.model, self.time, self.q = Model(chains), 0.0, np.zeros(len(names))
            self.info = EmbodimentInfo(
                "franka_lsharpa_rg20",
                Box(
                    (len(names),),
                    semantics=ActionSemantics("joint_pos", dim_labels=names),
                ),
                ObservationSpace(
                    state=StateSpec((StateField("joint_pos", (len(names),)),))
                ),
                control_hz=30.0,
            )

        def contribute_guardrails(self, action_space):
            from inspect_robots.approver import GuardrailContribution

            def review(action, store):
                events.append(("review", action.meta["stage"]))
                return action

            return GuardrailContribution(
                approvers=(("test guardrail", NS(review=review)),)
            )

        def observe(self):
            return Observation(
                state={"joint_pos": self.q.copy()},
                state_time=self.time,
                extra={"clock_id": "ros_sim" if state.simulated else "ros"},
            )

        def reset(self, scene, seed=None):
            events.append("reset")
            if state.reset_error:
                raise RuntimeError("reset failed")
            if getattr(self, "setup", None) is not None:
                self.setup(self, scene, seed)
            return self.observe()

        def step(self, action):
            time.sleep(1 / self.info.control_hz)
            events.append(("step", action.meta["stage"]))
            if action.meta["stage"] == state.fail_stage:
                raise RuntimeError("step failed")
            self.q, self.time = action.data.copy(), self.time + 1 / 30
            return StepResult(self.observe())

        def stop(self):
            events.append("stop")
            if state.stop_error:
                raise RuntimeError("stop failed")

        def close(self):
            events.append("body_closed")

    body = Body()

    def body_factory(path, **options):
        observed_configs.append(options)
        body.setup = options["setup"]
        return body

    class Ros:
        def __init__(self, name, **kwargs):
            self.clock = NS(
                id="ros_sim" if kwargs["use_sim_time"] else "ros",
                now_ns=lambda: round(body.time * 1e9),
            )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append("ros_closed")

    class Hands:
        def resolve(self, hand, names, positions):
            return dict(zip(names, positions)), 0.01

    class Gains:
        def __init__(self, ros, node, **kwargs):
            self.on_event = kwargs["on_event"]

        def validate(self, profiles):
            events.append("gains_validated")
            if state.gains_error:
                raise ValueError("missing gain parameters")

        def apply(self, values, restore):
            events.append("gains_applied")
            self.on_event({"event": "gains_applied"})

        def restore(self):
            events.append("gains_restored")
            self.on_event({"event": "gains_restored"})

    class Perception:
        def __init__(self, **kwargs):
            self.options = kwargs

        def resolve(self, config, observation):
            if state.cancelled:
                from lia_policies.lemon_cut import PolicyCancelled

                raise PolicyCancelled("cancelled")
            self.options["on_event"]({"event": "perception_resolved"})
            return dict.fromkeys(
                (
                    "lemon_pregrasp",
                    "lemon_grasp",
                    "lemon_lift",
                    "knife_above",
                    "knife_pregrasp",
                    "knife_grasp",
                    "knife_lift",
                ),
                np.eye(4),
            )

        def close(self):
            events.append("perception_closed")

    class Planner:
        def __init__(self, model, *args, **kwargs):
            self.model, self.joint_limits = (
                model,
                dict.fromkeys(names[:14], (-10.0, 10.0)),
            )
            planners.append(self)

        def plan(self, group=None, start=None, goal=None, **kwargs):
            if state.fail_stage == "planning_cancel":
                state.cancelled = True
            q = np.array([start[n] for n in names[:14]])
            return NS(
                joints=names[:14],
                model_digest="test-model",
                duration=0.1,
                sample=lambda t: (
                    q * (1 - min(t / 0.1, 1)),
                    np.zeros(14),
                    np.zeros(14),
                ),
            )

    def config(path, **options):
        return RobotConfig(
            control_hz=options.get("control_hz", 30.0), use_sim_time=state.simulated
        )

    class SceneControl:
        def __enter__(self):
            events.append("scene_opened")
            return self

        def __exit__(self, *args):
            events.append("scene_closed")

    class SceneEpisodes:
        def __init__(self, control):
            self.control = control

        def __call__(self, body, scene, seed):
            events.append(("scene_reset", seed))

    for name, module in {
        "lia_robots.core.ros": NS(Ros=Ros),
        "lia_robots.core.motion": NS(MotionLimits=lambda **kwargs: NS(**kwargs)),
        "lia_robots.robots.franka_lsharpa_rg20": NS(
            config=config, franka_lsharpa_rg20=body_factory, HandPresets=Hands
        ),
        "lia_robots.robots.gains": NS(ControllerGains=Gains),
        "lia_robots.planning.moveit": NS(MoveIt=Planner),
        "lia_robots.planning.pyroki": NS(Pyroki=Planner),
        "lia_sim.control": NS(SceneControl=SceneControl),
        "lia_sim.episode": NS(SceneEpisodes=SceneEpisodes),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("lia_policies.lemon_cut.perception.Perception", Perception)
    return NS(
        events=events,
        state=state,
        planners=planners,
        configs=observed_configs,
        data=data,
    )


@contextmanager
def recording(tmp_path):
    run = wb.init(dir=tmp_path)
    try:
        yield run
    finally:
        run.finish(exit_code=1 if sys.exc_info()[0] else 0)


@pytest.mark.parametrize("planner", ["moveit", "pyroki"])
def test_experiment_setup_then_complete_with_records(tmp_path, devices, planner):
    with recording(tmp_path) as run:
        with lemon_cut.experiment(
            {
                "robot_config": "test.yaml",
                "planner": planner,
                "gains": {"node": "/controller"},
            }
        ) as records:
            assert "reset" in devices.events
            assert not any(isinstance(e, tuple) for e in devices.events)
            for record in records:
                wb.log(record)
    records = [record.data for record in wb.read_records(run.path)]
    result = next(r for r in records if r["event"] == "lemon_cut_result")
    assert result["sequence_complete"] and result["physical_success"] is None
    assert (
        next(r for r in records if r["event"] == "episode_end")["termination_reason"]
        == "sequence_complete"
    )
    setup_record = next(r for r in records if r["event"] == "experiment_setup")
    assert setup_record["planner"] == planner
    assert setup_record["joint_names"] == setup_record["action_semantics"]["dim_labels"]
    assert len(setup_record["joint_names"]) == len(
        next(r["action"] for r in records if r["event"] == "step")
    )
    assert set(setup_record["trajectory_digests"]) == {"cut", "post_push"}
    assert all(
        len(bytes.fromhex(digest)) == 32
        for digest in setup_record["trajectory_digests"].values()
    )
    if planner == "pyroki":
        assert setup_record["policy_config"]["lemon"]["output_frame"] == "left_base"
        assert setup_record["policy_config"]["knife"]["output_frame"] == "right_base"
    assert devices.events[-3:] == ["body_closed", "perception_closed", "ros_closed"]
    assert devices.configs[0]["control_hz"] == 30.0
    assert [
        e[1] for e in devices.events if isinstance(e, tuple) and e[0] == "review"
    ] == [e[1] for e in devices.events if isinstance(e, tuple) and e[0] == "step"]


@pytest.mark.parametrize("fault", ["gains_error", "reset_error"])
def test_setup_failure_closes_resources(tmp_path, devices, fault):
    setattr(devices.state, fault, True)
    with recording(tmp_path):
        with pytest.raises((ValueError, RuntimeError)):
            with lemon_cut.experiment(
                {"robot_config": "test.yaml", "gains": {"node": "/controller"}}
            ):
                pytest.fail("setup should fail")
    assert "body_closed" in devices.events
    assert devices.events[-2:] == ["perception_closed", "ros_closed"]
    assert not any(isinstance(e, tuple) for e in devices.events)


def test_stop_error_still_restores_gains_and_closes(tmp_path, devices):
    devices.state.fail_stage, devices.state.stop_error = "cut_playback", True
    with recording(tmp_path):
        with pytest.raises(RuntimeError, match="stop failed"):
            with lemon_cut.experiment(
                {"robot_config": "test.yaml", "gains": {"node": "/controller"}}
            ) as records:
                for record in records:
                    wb.log(record)
    tail = devices.events[devices.events.index("stop") :]
    assert tail == [
        "stop",
        "gains_restored",
        "body_closed",
        "perception_closed",
        "ros_closed",
    ]


@pytest.mark.parametrize("cancel", [False, True])
def test_step_limit_or_cancel_does_not_claim_completion(tmp_path, devices, cancel):
    if cancel:
        devices.state.fail_stage = "planning_cancel"
    with recording(tmp_path) as run:
        with lemon_cut.experiment(
            {
                "robot_config": "test.yaml",
                "max_steps": 200 if cancel else 10,
                "gains": {"node": "/controller"},
            }
        ) as records:
            for record in records:
                wb.log(record)
    records = [record.data for record in wb.read_records(run.path)]
    result = next(r for r in records if r["event"] == "lemon_cut_result")
    assert not result["sequence_complete"] and result["physical_success"] is None
    assert result["cancelled"] is cancel
    if cancel:
        assert not any(r["event"] == "episode_end" for r in records)
    else:
        assert (
            next(r for r in records if r["event"] == "episode_end")[
                "termination_reason"
            ]
            == "max_steps"
        )


def test_simulator_setup_and_cancel_before_run(tmp_path, devices):
    devices.state.simulated = True
    with recording(tmp_path) as run:
        with lemon_cut.experiment({"robot_config": "test.yaml", "seed": 42}):
            assert ("scene_reset", 42) in devices.events
            devices.state.cancelled = True
    assert not any(isinstance(e, tuple) and e[0] == "step" for e in devices.events)
    assert devices.events[-4:] == [
        "body_closed",
        "perception_closed",
        "ros_closed",
        "scene_closed",
    ]
    records = [r.data for r in wb.read_records(run.path)]
    assert (
        next(r for r in records if r["event"] == "experiment_setup")["gains"]["node"]
        == "/lia_sim"
    )
    result = next(r for r in records if r["event"] == "lemon_cut_result")
    assert result["cancelled"] and not result["sequence_complete"]

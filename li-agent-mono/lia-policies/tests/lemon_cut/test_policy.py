from threading import Event
from types import SimpleNamespace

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
from inspect_robots.controller import DefaultController
from inspect_robots.types import Observation, StepResult

from lia_policies.lemon_cut import LemonCutPolicy
from lia_policies.lemon_cut.policy import HANDS, STAGES, PolicyCancelled


class MockRobot:
    def __init__(self, data, *, hz=20):
        self.names = (
            *data.trajectory.joint_names,
            *data.config["hand_joint_names"]["sharpa"],
            *data.config["hand_joint_names"]["g20"],
        )
        self.info = EmbodimentInfo(
            "test",
            Box(
                (len(self.names),),
                semantics=ActionSemantics("joint_pos", dim_labels=self.names),
            ),
            ObservationSpace(
                state=StateSpec((StateField("joint_pos", (len(self.names),)),))
            ),
            control_hz=hz,
        )
        self.positions = np.zeros(len(self.names))
        self.time, self.actions, self.frozen, self.stopped = 0.0, [], False, False

    def observe(self):
        return Observation(
            state={"joint_pos": self.positions.copy()}, state_time=self.time
        )

    def step(self, action):
        self.actions.append((self.time, action))
        if not self.frozen:
            self.positions = action.data.copy()
        self.time += 1 / self.info.control_hz
        return StepResult(self.observe())

    def close(self):
        self.stopped = True


class Hands:
    def resolve(self, hand, names, positions):
        return dict(
            zip(names, positions, strict=True)
        ), 0.01 if hand == "sharpa_left" else 1.0


class Gains:
    def __init__(self):
        self.active, self.profiles = False, []

    def validate(self, profiles):
        pass

    def apply(self, values, restore):
        self.active = True
        self.profiles.append((values, restore))

    def restore(self):
        self.active = False


class PlannedTrajectory:
    def __init__(self, joints, start, *, duration=0.1):
        self.joints, self.start, self.duration = (
            tuple(joints),
            np.asarray(start),
            duration,
        )
        self.model_digest = "test-model"
        self.sampled = []

    def sample(self, time):
        self.sampled.append(time)
        return (
            self.start * (1 - min(time / self.duration, 1.0)),
            np.zeros_like(self.start),
            np.zeros_like(self.start),
        )


class Motion:
    def __init__(self, data, robot):
        self.data, self.robot = data, robot
        names = data.trajectory.joint_names
        self.model = SimpleNamespace(
            state=lambda values: dict(values),
            digest="test-model",
            chains=(SimpleNamespace(joints=names, urdf_joints=names),),
        )
        self.joint_limits = dict.fromkeys(names, (-10.0, 10.0))
        self.calls, self.trajectories = [], []

    def plan(self, group, start, goal, **options):
        self.calls.append(dict(group=group, start=start, goal=goal, **options))
        names = self.data.trajectory.joint_names
        trajectory = PlannedTrajectory(names, [start[n] for n in names])
        self.trajectories.append(trajectory)
        return trajectory


def setup(data, **kwargs):
    robot, gains, events = MockRobot(data), Gains(), []
    motion = Motion(data, robot)
    policy = LemonCutPolicy(
        robot.info,
        data=data,
        perception=SimpleNamespace(
            resolve=lambda config, observation: dict.fromkeys(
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
        ),
        motion=motion,
        hands=Hands(),
        gains=gains,
        on_stage=events.append,
        **kwargs,
    )
    return policy, robot, gains, events


def run(policy, robot, *, before=None):
    controller, store = DefaultController(), {}
    observation = robot.observe()
    policy.reset(None)
    for tick in range(1000):
        if before:
            before(policy, robot)
        action = controller.next_action(policy, observation, tick, store)
        observation = robot.step(action).observation
        if policy.result()["sequence_complete"]:
            return policy.result()
    raise AssertionError("sequence did not terminate")


def test_inspect_loop_preserves_stages_and_recorded_samples(data):
    policy, robot, gains, events = setup(data)
    result = run(policy, robot)
    assert result["completed_stages"] == list(STAGES)
    assert result["physical_success"] is None
    assert robot.actions[-1][1].meta["request_stop"] is True
    assert robot.actions[-1][1].meta["stop_reason"] == "sequence_complete"
    assert not gains.active
    assert (
        gains.profiles
        == [(data.config["gains"]["cut_hold"], data.config["gains"]["nominal"])] * 2
    )
    assert [e["stage"] for e in events if e["event"] == "stage_completed"] == list(
        STAGES
    )
    for stage, source in [
        ("cut_playback", data.trajectory),
        ("post_push_cut", data.post_push_trajectory),
    ]:
        samples = [
            (time, action)
            for time, action in robot.actions
            if action.meta["stage"] == stage and "point_index" in action.meta
        ]
        assert [a.meta["point_index"] for _, a in samples] == list(
            range(len(source.points))
        )
        for (time, action), point in zip(samples, source.points, strict=True):
            np.testing.assert_array_equal(action.data[:14], point.positions)
            assert time - samples[0][0] == pytest.approx(point.time_from_start_s)
        assert len(samples) < len(
            [a for _, a in robot.actions if a.meta["stage"] == stage]
        )
    for stage in HANDS:
        times = [t for t, a in robot.actions if a.meta["stage"] == stage]
        assert times[-1] - times[0] >= 0.2


@pytest.mark.parametrize(
    "component,stage",
    [
        ("perception", "detect_lemon"),
        ("motion", "lemon_pregrasp"),
        ("gains", "cut_gains"),
    ],
)
def test_failed_dependency_latches_and_blocks_following_stages(data, component, stage):
    policy, robot, gains, _ = setup(data)

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    setattr(
        getattr(policy, component),
        {"perception": "resolve", "motion": "plan", "gains": "apply"}[component],
        fail,
    )
    with pytest.raises(RuntimeError, match="injected failure"):
        run(policy, robot)
    assert policy.result()["stage"] == stage
    assert policy.result()["completed_stages"] == list(STAGES[: STAGES.index(stage)])
    with pytest.raises(RuntimeError, match="reset"):
        policy.act(robot.observe())
    robot.close()
    policy.close()
    assert not gains.active


def test_cancel_during_cut_returns_no_further_action_and_caller_restores_gains(data):
    cancelled = Event()
    policy, robot, gains, _ = setup(data, cancelled=cancelled)

    def cancel(policy, robot):
        if policy.stage == "cut_playback":
            cancelled.set()

    with pytest.raises(PolicyCancelled):
        run(policy, robot, before=cancel)
    assert policy.result()["execution_status"] == "cancelled"
    assert not policy.result()["sequence_complete"]
    robot.close()
    policy.close()
    assert robot.stopped and not gains.active


def test_hand_presets_hold_for_configured_duration_without_requiring_arrival(data):
    policy, robot, _, _ = setup(data, arrival_timeout_s=0.2)
    step = robot.step

    def blocked_hand(action):
        step(action)
        robot.positions[14:] = 0.0
        return StepResult(robot.observe())

    robot.step = blocked_hand
    result = run(policy, robot)
    assert result["sequence_complete"]
    assert result["physical_success"] is None
    for stage, (obj, command, _) in HANDS.items():
        preset = data.config["hand_profiles"][data.config[obj]["hand_profile"]][
            "commands"
        ][command]
        transport = data.config["hand_transport"]
        dwell = (
            preset.get("duration_sec", transport["default_duration_sec"])
            + (transport["repeat_count"] - 1) * transport["publish_period_sec"]
        )
        times = [t for t, action in robot.actions if action.meta["stage"] == stage]
        assert dwell <= times[-1] - times[0] < dwell + 2 / robot.info.control_hz


def test_duplicate_observation_reuses_target_without_advancing_task(data):
    policy, robot, _, _ = setup(data)
    observation = robot.observe()
    for _ in range(1000):
        action = policy.act(observation).actions[0]
        completed = list(policy.completed)
        repeated = policy.act(observation).actions[0]
        np.testing.assert_array_equal(repeated.data, action.data)
        assert repeated.meta == action.meta
        assert policy.completed == completed
        if policy.result()["sequence_complete"]:
            break
        observation = robot.step(action).observation
    else:
        raise AssertionError("sequence did not terminate")


@pytest.mark.parametrize("time", [-0.1, float("nan"), float("inf")])
def test_backward_or_invalid_source_time_is_rejected(data, time):
    policy, robot, _, _ = setup(data)
    policy.act(robot.observe())
    robot.time = time
    with pytest.raises(ValueError, match="time"):
        policy.act(robot.observe())


def test_feedback_gap_accepts_float32_clock_boundary_but_rejects_next_tick(data):
    policy, robot, _, _ = setup(data)
    while policy.stage != "lemon_pregrasp_hand":
        robot.step(policy.act(robot.observe()).actions[0])
    policy.act(robot.observe())
    tick = float(np.float32(1 / 120))
    robot.time += 24 * tick
    policy.act(robot.observe())
    robot.time += 25 * tick
    with pytest.raises(TimeoutError, match="gap"):
        policy.act(robot.observe())


def test_insufficient_control_rate_rejects_recording_without_resampling(data):
    robot, gains = MockRobot(data, hz=5), Gains()
    with pytest.raises(ValueError, match="frequency"):
        LemonCutPolicy(
            robot.info,
            data=data,
            perception=None,
            motion=Motion(data, robot),
            hands=Hands(),
            gains=gains,
        )


def test_delayed_playback_preserves_all_points_and_does_not_catch_up(data):
    policy, robot, _, _ = setup(data, max_observation_gap_s=0.5)
    delayed = set()

    def delay(policy, robot):
        if robot.actions:
            action = robot.actions[-1][1]
            stage = action.meta["stage"]
            if action.meta.get("point_index") == 0 and stage not in delayed:
                robot.time += 0.15
                delayed.add(stage)

    assert run(policy, robot, before=delay)["sequence_complete"]
    for stage, source in [
        ("cut_playback", data.trajectory),
        ("post_push_cut", data.post_push_trajectory),
    ]:
        samples = [
            (t, a)
            for t, a in robot.actions
            if a.meta["stage"] == stage and "point_index" in a.meta
        ]
        assert [a.meta["point_index"] for _, a in samples] == list(
            range(len(source.points))
        )
        actual = np.array([t for t, _ in samples])
        expected = np.array([point.time_from_start_s for point in source.points])
        assert actual[-1] - actual[0] > expected[-1] - expected[0]
        assert np.all(np.diff(actual) >= np.diff(expected) - 1e-8)
        for (_, action), point in zip(samples, source.points, strict=True):
            np.testing.assert_array_equal(action.data[:14], point.positions)
            assert action.meta["point_time_s"] == point.time_from_start_s
        np.testing.assert_allclose(
            [a.meta["playback_time_s"] for _, a in samples], actual - actual[0]
        )


def test_stale_playback_feedback_latches_failure(data):
    policy, robot, _, _ = setup(data)

    def delay(policy, robot):
        if policy.stage == "cut_playback" and any(
            a.meta.get("point_index") == 0 and a.meta["stage"] == "cut_playback"
            for _, a in robot.actions
        ):
            robot.time += 1.0

    controller, store = DefaultController(), {}
    for tick in range(1000):
        delay(policy, robot)
        try:
            action = controller.next_action(policy, robot.observe(), tick, store)
        except TimeoutError:
            break
        robot.step(action)
    else:
        pytest.fail("missed trajectory deadline was accepted")
    assert policy.result()["execution_status"] == "failed"


def test_reset_starts_a_new_sequence_without_old_actions(data):
    policy, robot, _, _ = setup(data)
    run(policy, robot)
    policy.reset(None)
    assert policy.result()["completed_stages"] == []
    action = policy.act(robot.observe()).actions[0]
    assert action.meta["stage"] == "detect_lemon"


def test_empty_plan_fails_before_motion(data):
    policy, robot, _, _ = setup(data)
    policy.motion.plan = lambda **kwargs: PlannedTrajectory((), (), duration=-1.0)
    with pytest.raises(ValueError, match="trajectory"):
        run(policy, robot)


def test_slow_planning_rechecks_feedback_before_sending_first_point(data):
    policy, robot, _, _ = setup(data)
    original = policy.motion.plan

    def slow(**kwargs):
        result = original(**kwargs)
        robot.time += 1.0
        return result

    policy.motion.plan = slow
    assert run(policy, robot)["sequence_complete"]


def test_drift_during_planning_rejects_the_stale_start(data):
    policy, robot, _, _ = setup(data)
    original = policy.motion.plan

    def drift(**kwargs):
        result = original(**kwargs)
        robot.time += 1.0
        robot.positions[0] += 0.2
        robot.frozen = True
        return result

    policy.motion.plan = drift
    with pytest.raises(ValueError, match="start moved"):
        run(policy, robot)


def test_planner_returning_a_different_start_cannot_send_its_first_point(data):
    policy, robot, _, _ = setup(data)
    policy.motion.plan = lambda **kwargs: PlannedTrajectory(
        data.trajectory.joint_names, [0.5] * 14
    )
    with pytest.raises(ValueError, match="trajectory start"):
        run(policy, robot)
    assert not any("point_index" in a.meta for _, a in robot.actions)


@pytest.mark.parametrize("component", ["perception", "motion"])
def test_cancel_during_dependency_returns_no_action(data, component):
    cancelled = Event()
    policy, robot, _, _ = setup(data, cancelled=cancelled)
    name = "resolve" if component == "perception" else "plan"
    original = getattr(getattr(policy, component), name)
    calls = []

    def cancel(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(len(robot.actions))
        cancelled.set()
        return result

    setattr(getattr(policy, component), name, cancel)
    with pytest.raises(PolicyCancelled):
        run(policy, robot)
    assert len(robot.actions) == calls[0]
    assert policy.result()["execution_status"] == "cancelled"


def test_nonmoving_joints_keep_their_last_command(data):
    policy, robot, _, _ = setup(data)
    run(policy, robot)
    previous = None
    for _, action in robot.actions:
        if action.meta["stage"] == "cut_playback" and previous is not None:
            np.testing.assert_array_equal(action.data[14:], previous.data[14:])
        previous = action


def test_task_calls_planner_directly_and_samples_planned_motion(data):
    policy, robot, _, _ = setup(data)
    run(policy, robot)
    requests = policy.motion.calls
    assert requests[0]["group"] == "left_arm"
    assert requests[0]["planner"] == "RRTConnectkConfigDefault"
    assert set(requests[0]["start"]) == set(robot.names)
    assert requests[1]["planner"] == "LIN"
    assert requests[1]["reference_frame"] == "lia_root"
    assert requests[0]["seed"] == dict(
        zip(
            data.trajectory.joint_names[:7],
            data.config["lemon"]["pregrasp_target"]["ik_seed_qpos"],
        )
    )
    assert all(
        any(0 < t < trajectory.duration for t in trajectory.sampled)
        for trajectory in policy.motion.trajectories
    )


def test_plan_samples_produce_intermediate_actions(data):
    policy, robot, _, _ = setup(data)
    original = policy.motion.plan

    def moving(**kwargs):
        trajectory = original(**kwargs)
        trajectory.sample = lambda t: (
            trajectory.start + np.sin(np.pi * min(t / 0.1, 1.0)) * 0.001,
            np.zeros(14),
            np.zeros(14),
        )
        return trajectory

    policy.motion.plan = moving
    run(policy, robot)
    actions = [
        action
        for _, action in robot.actions
        if action.meta["stage"] == "lemon_pregrasp" and "plan_time_s" in action.meta
    ]
    assert any(
        0 < action.meta["plan_time_s"] < 0.1 and action.data[0] > 0
        for action in actions
    )


@pytest.mark.parametrize("invalid_result", [False, True])
def test_planning_diagnostics_report_failure_with_operation_id(data, invalid_result):
    policy, robot, _, events = setup(data)

    def fail(*args, **kwargs):
        if invalid_result:
            return PlannedTrajectory((), [], duration=-1.0)
        raise RuntimeError("planner unavailable")

    policy.motion.plan = fail
    message = "invalid planned trajectory" if invalid_result else "planner unavailable"
    with pytest.raises((RuntimeError, ValueError), match=message):
        run(policy, robot)
    started = next(e for e in events if e["event"] == "planning_started")
    failed = next(e for e in events if e["event"] == "planning_failed")
    assert started["operation_id"] == failed["operation_id"]
    assert failed["duration_seconds"] >= 0
    assert failed["error"] == message
    assert not any(e["event"] == "planning_completed" for e in events)
    assert any(e["event"] == "stage_failed" for e in events)

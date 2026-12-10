from types import SimpleNamespace as NS
from contextlib import contextmanager
from contextvars import ContextVar
import threading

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
from inspect_robots.types import Action, Observation, StepResult

from lia_workbench.experiments.rgbdwam.embodiment import BinaryWuji, model_observation


ARMS = tuple(tuple(f"{side}_joint{i}" for i in range(7)) for side in ("left", "right"))
HANDS = tuple(
    tuple(
        f"{side}_finger{i}_{joint}"
        for i in range(5)
        for joint in ("flex", "abd", "pip", "dip")
    )
    for side in ("l", "r")
)
NAMES = (*ARMS[0], *ARMS[1], *HANDS[0], *HANDS[1])


class Scope:
    current = ContextVar("test_commands")

    def __init__(self):
        self.cancelled = False
        self.lock = threading.RLock()

    @contextmanager
    def activate(self):
        token = self.current.set(self)
        try:
            yield
        finally:
            self.current.reset(token)

    @contextmanager
    def dispatch(self):
        with self.lock:
            if self.cancelled:
                raise RuntimeError("dispatch cancelled")
            yield

    def cancel(self):
        with self.lock:
            self.cancelled = True


class Body:
    def __init__(self, names=NAMES):
        self.names = names
        self.q = dict.fromkeys(names, 0.0)
        self.calls = []
        self.clock = NS(now_ns=lambda: 3_000_000_000)
        self.model = NS(
            chains=tuple(
                NS(name=side + "_arm", joints=joints)
                for side, joints in zip(("left", "right"), ARMS)
            )
        )
        self.info = EmbodimentInfo(
            "wuji",
            Box(
                (54,),
                np.full(54, -2.0),
                np.full(54, 2.0),
                ActionSemantics("joint_pos", dim_labels=names),
            ),
            ObservationSpace(state=StateSpec((StateField("joint_pos", (54,)),))),
            control_hz=30.0,
        )

    def reset(self, scene, seed=None):
        self.calls.append("reset")
        return self.observation(1.0)

    def step(self, action):
        self.calls.append(action)
        return StepResult(self.observation(2.0))

    def observation(self, stamp):
        return Observation(
            state={
                "joint_pos": np.array([self.q[n] for n in self.names]),
                "head_depth": np.ones((2, 3, 1), np.float32),
            },
            state_time=stamp,
            instruction="test",
            images={f"cam{i}": np.zeros((2, 3, 3), np.uint8) for i in range(3)},
            image_times={f"cam{i}": 1.0 for i in range(3)},
            extra={
                "sensors": {
                    **{
                        f"cam{i}": {
                            "sample_id": f"cam{i}:1",
                            "kind": "image",
                            "frame_id": "optical",
                        }
                        for i in range(3)
                    },
                    "head_depth": {
                        "sample_id": "depth:1",
                        "kind": "depth",
                        "unit": "m",
                        "frame_id": "optical",
                    },
                },
                "clock_id": "test",
            },
        )

    def get_observation(self):
        self.calls.append("get_observation")
        return self.observation(3.0)

    def stop(self):
        self.calls.append("stop")

    def close(self):
        self.calls.append("close")


def proxy(body=None):
    return BinaryWuji(
        body or Body(),
        hand_names=HANDS,
        thresholds=((0.4, 0.6), (0.4, 0.6)),
        presets={
            "left": {"open": [0.0] * 20, "grasp": [0.8] * 20},
            "right": {"open": [0.1] * 20, "grasp": [0.9] * 20},
        },
    )


def test_binary_proxy_maps_named_joints_and_returns_measured_feedback():
    body = Body(tuple(reversed(NAMES)))
    view = proxy(body)
    view.reset(None)
    target = np.array([0.2] * 7 + [1.0] + [0.3] * 7 + [0.0])
    result = view.step(Action(target, meta={"inference_id": "test"}))
    sent = dict(zip(body.names, body.calls[-1].data))
    assert [sent[n] for n in ARMS[0]] == [0.2] * 7
    assert [sent[n] for n in ARMS[1]] == [0.3] * 7
    assert [sent[n] for n in HANDS[0]] == [0.8] * 20
    assert [sent[n] for n in HANDS[1]] == [0.1] * 20
    np.testing.assert_array_equal(
        result.observation.state["joint_position"], np.zeros(16)
    )
    assert result.observation.state["joint_pos"].shape == (54,)
    assert body.calls[-1].meta["inference_id"] == "test"
    view.stop()
    view.close()
    assert body.calls[-2:] == ["stop", "close"]


def test_feedback_uses_hysteresis_and_does_not_share_stream_state():
    view = proxy()
    first, second = view.feedback(), view.feedback()
    opened, grasped, gray = np.zeros(54), np.ones(54), np.full(54, 0.5)
    assert first(opened)[7] == 0
    assert second(grasped)[7] == 1
    assert first(gray)[7] == 0
    assert second(gray)[7] == 1
    first.reset()
    with pytest.raises(ValueError, match="ambiguous"):
        first(gray)


def test_get_observation_reads_measured_feedback_without_commands():
    body = Body()
    view = proxy(body)
    view.reset(None)
    body.q.update({name: 0.8 for name in HANDS[0]})
    observation = view.get_observation()
    assert body.calls == ["reset", "get_observation"]
    assert observation.state["joint_position"][7] == 1
    assert observation.state_time == 3.0
    assert set(observation.images) == {"cam0", "cam1", "cam2"}
    assert observation.extra["sensors"]["cam0"]["sample_id"] == "cam0:1"


@pytest.mark.parametrize(
    "unit,dtype,value", [("m", np.float32, 0.75), ("mm", np.uint16, 750)]
)
def test_model_inputs_convert_depth_preserving_source_observation(unit, dtype, value):
    observation = proxy().get_observation()
    observation.state["head_depth"] = np.full((2, 3, 1), value, dtype)
    observation.extra["sensors"]["head_depth"]["unit"] = unit
    sample = model_observation(
        observation, head="cam0", depth_key="head_depth", simulated=False
    )
    np.testing.assert_array_equal(sample.extra["depth_m"], np.full((2, 3), 0.75))
    assert sample.images["head"] is observation.images["cam0"]
    assert sample.image_times["head"] == observation.image_times["cam0"]
    assert sample.extra["sensors"]["depth"]["sample_id"] == "depth:1"
    assert sample.extra["sensors"]["depth"]["unit"] == "m"
    assert observation.extra["sensors"]["head_depth"]["unit"] == unit
    assert set(observation.images) == {"cam0", "cam1", "cam2"}
    assert np.all(observation.state["head_depth"] == value)


def test_simulated_depth_uses_official_invalid_pixel_convention():
    observation = proxy().get_observation()
    depth = np.array([np.nan, np.inf, -np.inf, 2.0, 0.7, 0.0], np.float32).reshape(
        2, 3, 1
    )
    observation.state["head_depth"] = depth
    sample = model_observation(
        observation, head="cam0", depth_key="head_depth", simulated=True
    )
    np.testing.assert_allclose(
        sample.extra["depth_m"], [[1.5, 1.5, 0.0], [1.5, 0.7, 0.0]]
    )
    assert sample.extra["sensors"]["depth"]["invalid_pixels"] == 3
    assert np.isnan(depth[0, 0, 0]) and np.isposinf(depth[0, 1, 0])


def test_blocked_inference_only_execution_steps_advance_history():
    from lia_policies.rgbdwam import RgbdWamPolicy

    view = proxy()
    latest = view.get_observation()
    entered, release = threading.Event(), threading.Event()
    consumed = []

    def predict():
        entered.set()
        assert release.wait(2)
        return np.zeros((32, 16))

    client = NS(reset=lambda: None, update=consumed.append, predict=predict)

    def prepare(_):
        return model_observation(
            latest, head="cam0", depth_key="head_depth", simulated=False
        )

    policy = RgbdWamPolicy(view.info, client=client, prepare_observation=prepare)
    result = []
    worker = threading.Thread(target=lambda: result.append(policy.act(None)))
    worker.start()
    assert entered.wait(1)
    for i in range(1, 5):
        latest = view.get_observation()
        latest.images["cam0"][:] = i
        latest.image_times["cam0"] = 1 + i * 0.05 + 0.001
        latest.extra["sensors"]["cam0"]["sample_id"] = f"cam0:{i + 1}"
    assert len(consumed) == 1 and consumed[0].images["head"].sum() == 0
    release.set()
    worker.join(2)
    assert not worker.is_alive() and len(result) == 1
    policy.act(None)
    policy.act(None)
    assert [obs.extra["frame_index"] for obs in consumed] == [0, 1, 2]
    assert [int(obs.images["head"][0, 0, 0]) for obs in consumed] == [0, 4, 4]
    assert consumed[1].extra["sensors"] == consumed[2].extra["sensors"]


def test_cancellation_stops_body_during_blocked_inference_and_prevents_action():
    from lia_workbench.execution import _stop_signal
    from lia_workbench.experiments.rgbdwam import _CancellableWuji
    from lia_workbench.experiments.rgbdwam.embodiment import ExperimentCancelled
    from lia_policies.rgbdwam import RgbdWamPolicy

    body = Body()
    view = _CancellableWuji(
        body,
        hand_names=HANDS,
        thresholds=((0.4, 0.6), (0.4, 0.6)),
        presets={
            s: {"open": [0.0] * 20, "grasp": [0.8] * 20} for s in ("left", "right")
        },
        command_scope=Scope,
    )
    stop, entered, release, stopped = (threading.Event() for _ in range(4))
    original_stop = body.stop

    def stop_body():
        original_stop()
        stopped.set()

    body.stop = stop_body

    def predict():
        entered.set()
        assert release.wait(2)
        return np.zeros((32, 16))

    policy = RgbdWamPolicy(
        view.info, client=NS(update=lambda _: None, predict=predict), check=view.check
    )
    errors = []

    def run():
        token = _stop_signal.set(stop)
        try:
            view.reset(None)
            policy.act(view.get_observation())
        except Exception as error:
            errors.append(error)
        finally:
            view.close()
            _stop_signal.reset(token)

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert entered.wait(1)
        stop.set()
        assert stopped.wait(0.5)
        assert worker.is_alive()
    finally:
        release.set()
        worker.join(2)
    assert len(errors) == 1 and isinstance(errors[0], ExperimentCancelled)
    assert not any(isinstance(call, Action) for call in body.calls)
    assert body.calls[-1] == "close"


@pytest.mark.parametrize("dispatch_after_wait", [False, True])
def test_stop_does_not_wait_for_step_and_prevents_late_dispatch(dispatch_after_wait):
    from lia_workbench.experiments.rgbdwam import _CancellableWuji

    body = Body()
    view = _CancellableWuji(
        body,
        hand_names=HANDS,
        thresholds=((0.4, 0.6), (0.4, 0.6)),
        presets={
            s: {"open": [0.0] * 20, "grasp": [0.8] * 20} for s in ("left", "right")
        },
        command_scope=Scope,
    )
    entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
    original_step, original_stop = body.step, body.stop
    errors = []

    def step(action):
        scope = Scope.current.get()
        if not dispatch_after_wait:
            with scope.dispatch():
                original_step(action)
        entered.set()
        assert release.wait(2)
        if dispatch_after_wait:
            with scope.dispatch():
                original_step(action)
        return StepResult(body.reset(None))

    def stop():
        original_stop()
        stopped.set()

    def run():
        try:
            view.step(Action(np.zeros(16)))
        except Exception as error:
            errors.append(error)

    body.step, body.stop = step, stop
    worker = threading.Thread(target=run)
    worker.start()
    assert entered.wait(1)
    stopper = threading.Thread(target=view.stop)
    stopper.start()
    try:
        assert stopped.wait(0.3)
    finally:
        release.set()
        worker.join(2)
        stopper.join(2)
    if dispatch_after_wait:
        assert len(errors) == 1 and "dispatch cancelled" in str(errors[0])
        assert not any(isinstance(call, Action) for call in body.calls)
    else:
        assert not errors


@pytest.fixture
def composition(monkeypatch, tmp_path):
    from dataclasses import dataclass, field
    import json
    import sys
    from lia_workbench.experiments import rgbdwam
    from lia_policies.rgbdwam import runtime

    @dataclass
    class Model:
        chains: tuple
        digest: str = "test"

    @dataclass
    class Camera:
        topic: str = "/head"
        height: int = 2
        width: int = 3

    @dataclass
    class Sensor:
        kind: str
        topic: str
        height: int
        width: int
        encoding: str

    @dataclass
    class Config:
        cameras: dict = field(
            default_factory=lambda: {f"cam{i}": Camera() for i in range(3)}
        )
        sensors: dict = field(default_factory=dict)
        use_sim_time: bool = False
        control_hz: float = 30.0

    events, records, state = [], [], NS(cancel=False, fail=None)
    body = Body()
    body.model = Model(body.model.chains)
    original_reset, original_step, original_get = (
        body.reset,
        body.step,
        body.get_observation,
    )

    def reset(*args, **kwargs):
        if state.fail == "reset":
            raise RuntimeError("reset failed")
        return original_reset(*args, **kwargs)

    def step(action):
        if state.fail == "step":
            raise RuntimeError("step failed")
        return original_step(action)

    def get_observation():
        if state.fail == "observation":
            raise RuntimeError("observation failed")
        return original_get()

    body.reset, body.step, body.get_observation = reset, step, get_observation

    class Runtime:
        def __init__(self, *args, **kwargs):
            events.append("model_open")
            if state.fail == "model":
                raise RuntimeError("model failed")
            self.runtime = NS(texts={"test"})

        def reset(self):
            events.append("model_reset")

        def update(self, observation):
            events.append(("frame", observation.extra["frame_index"]))
            assert observation.state_time == 3.0
            assert set(observation.images) == {"head"}
            assert observation.extra["sensors"]["depth"]["sample_id"] == "depth:1"

        def predict(self):
            if state.fail == "predict":
                raise RuntimeError("predict failed")
            return np.zeros((32, 16))

        def close(self):
            events.append("model_close")

    def config(path, **options):
        return Config(
            sensors={
                key: Sensor(**value)
                for key, value in options.get("sensors", {}).items()
            }
        )

    def make_body(*args, **options):
        state.body_options = options
        return body

    modules = {
        "lia_robots.core.control": NS(CommandScope=Scope),
        "lia_robots.robots.devices": NS(
            wuji=lambda side: NS(joints=HANDS[side == "right"], unit="rad")
        ),
        "lia_robots.robots.franka_wuji": NS(config=config, franka_wuji=make_body),
        "lia_robots.robots.sensors": NS(SensorConfig=Sensor),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runtime, "BundleRuntime", Runtime)
    monkeypatch.setattr(rgbdwam, "log", records.append)
    monkeypatch.setattr("lia_workbench.log", records.append)
    monkeypatch.setattr(rgbdwam, "cancelled", lambda: state.cancel)
    monkeypatch.setattr("lia_workbench.execution.cancelled", lambda: state.cancel)
    calibration = tmp_path / "metadata/binary_policy/meta/calibration.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text(
        json.dumps(
            {
                "thresholds": {
                    side: {"open_below": 0.4, "grasp_above": 0.6}
                    for side in ("left", "right")
                }
            }
        )
    )
    return (
        rgbdwam,
        {"bundle": str(tmp_path), "instruction": "test", "max_steps": 2},
        body,
        events,
        records,
        state,
    )


def test_experiment_composes_and_cleans_up(composition):
    module, config, body, events, records, _ = composition
    with module.experiment(config) as stream:
        steps = list(stream)
    assert [x["event"] for x in steps] == ["step", "step", "episode_end"]
    assert events[-1] == "model_close"
    assert "stop" in body.calls and body.calls[-1] == "close"
    assert ("frame", 0) in events and ("frame", 1) in events
    assert steps[0]["info"]["command_joint_pos"].shape == (54,)
    assert body.calls.count("get_observation") == 2
    setup = next(item for item in records if item["event"] == "experiment_setup")
    assert setup["body_config"]["sensors"]["head_depth"]["kind"] == "depth"
    assert set(setup["body_config"]["cameras"]) == {"cam0", "cam1", "cam2"}
    assert composition[-1].body_options["sensors"]["head_depth"]["encoding"] == "32FC1"
    assert set(steps[0]["observation"]["images"]) == {"cam0", "cam1", "cam2"}
    assert steps[0]["observation"]["state"]["head_depth"].shape == (2, 3, 1)
    assert records[-1]["event"] == "rgbdwam_end"


def test_experiment_preserves_configured_depth_and_other_sensors(composition):
    module, config, _, _, records, state = composition
    depth = {
        "kind": "depth",
        "topic": "/head/aligned_depth",
        "height": 2,
        "width": 3,
        "encoding": "16UC1",
    }
    tactile = {
        "kind": "tactile_depth",
        "topic": "/hand/depth",
        "height": 4,
        "width": 4,
        "encoding": "32FC1",
    }
    config["body"] = {"sensors": {"head_depth": depth, "tactile": tactile}}
    with module.experiment(config) as stream:
        list(stream)
    assert state.body_options["sensors"] == config["body"]["sensors"]
    setup = next(item for item in records if item["event"] == "experiment_setup")
    assert setup["depth_sensor"] == depth


@pytest.mark.parametrize("failure", ["reset", "step", "predict", "observation"])
def test_experiment_failure_stops_body_before_model_cleanup(composition, failure):
    module, config, body, events, _, state = composition
    state.fail = failure
    with pytest.raises((RuntimeError, BufferError), match="failed|full"):
        with module.experiment(config) as stream:
            list(stream)
    assert "stop" in body.calls and body.calls[-1] == "close"
    assert events[-1] == "model_close"


def test_model_startup_failure_does_not_open_robot(composition):
    module, config, body, events, _, state = composition
    state.fail = "model"
    with pytest.raises(RuntimeError, match="model failed"):
        with module.experiment(config):
            pass
    assert body.calls == []
    assert events == ["model_open"]


def test_dispatch_cancelled_by_operator_is_a_clean_experiment_exit(composition):
    from inspect_robots.errors import SafetyAbort

    module, config, body, events, records, state = composition

    def step(action):
        state.cancel = True
        raise SafetyAbort("control call was cancelled before dispatch")

    body.step = step
    with module.experiment(config) as stream:
        assert list(stream) == []
    assert "stop" in body.calls and events[-1] == "model_close"
    assert records[-1]["cancelled"] is True


def test_recording_failure_still_stops_and_releases_experiment(
    composition, monkeypatch
):
    module, config, body, events, records, _ = composition

    def log(record):
        if record.get("event") == "reset":
            raise RuntimeError("recording worker failed")
        records.append(record)

    monkeypatch.setattr("lia_workbench.log", log)
    with pytest.raises(RuntimeError, match="recording worker failed"):
        with module.experiment(config) as stream:
            list(stream)
    assert "stop" in body.calls and body.calls[-1] == "close"
    assert events[-1] == "model_close"

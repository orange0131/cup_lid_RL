from contextlib import ExitStack
from dataclasses import asdict

import numpy as np
import pytest

pytest.importorskip("inspect_robots")
pytest.importorskip("lia_robots")
pytest.importorskip("websockets.sync.server")
from inspect_robots.scene import Scene
from inspect_robots.types import Action, Observation, StepResult
from lia_robots.daemon import EmbodimentServer
from lia_robots.robots.mock import MockEmbodiment
from lia_robots.robots.remote import connect
import lia_workbench as wb
from lia_workbench.integrations.inspect import observation_data, observation_from_data


def observation(stamp=2.0):
    return Observation(
        images={
            "raw": np.arange(6, dtype=np.uint8).reshape(2, 3, 1)[:, ::-1],
            "deformation": np.full((2, 3, 1), 255, np.uint8),
        },
        state={
            "joint_pos": np.array([0.1, 0.2]),
            "wrench": np.array([1, -2, 3, 0.1, -0.2, 0.3]),
            "depth": np.array([0, 256, 65535, 1, 2, 3], dtype=">u2").reshape(2, 3, 1),
            "metric_depth": np.array(
                [np.nan, np.inf, 0, 0.125, 1, 2], np.float32
            ).reshape(2, 3, 1),
        },
        image_times={"raw": stamp, "deformation": stamp + 0.01},
        state_time=stamp,
        instruction="touch",
        extra={
            "sensors": {
                "wrench": {
                    "stamp_ns": 2_000_000_123,
                    "frame_id": "thumb",
                    "unit": "N,N,N,N*m,N*m,N*m",
                    "timestamp_source": "publisher",
                    "clock_id": "ros",
                }
            },
            "tuple": (True, None),
            "epoch": 1,
        },
    )


def assert_observation(actual, expected):
    for field in ("images", "state"):
        assert getattr(actual, field).keys() == getattr(expected, field).keys()
        for key, array in getattr(expected, field).items():
            value = getattr(actual, field)[key]
            np.testing.assert_array_equal(value, array)
            assert value.dtype == array.dtype
    for field in ("image_times", "state_time", "instruction", "extra"):
        assert getattr(actual, field) == getattr(expected, field)


class SensorBody(MockEmbodiment):
    def reset(self, scene, *, seed=None):
        super().reset(scene, seed=seed)
        return observation()

    def step(self, action):
        super().step(action)
        return StepResult(observation(3.0))


@pytest.mark.parametrize("remote", [False, True])
def test_optional_adapter_consumes_local_and_remote_reset_step(remote, tmp_path):
    with ExitStack() as stack:
        body = SensorBody()
        if remote:
            server = stack.enter_context(
                EmbodimentServer(
                    body, robot_id="test", endpoint=f"unix://{tmp_path}/body.sock"
                )
            )
            body = stack.enter_context(connect(server.endpoint, robot_id="test"))
        else:
            stack.callback(body.close)
        model = body.model
        run = wb.init(
            project="robot-test",
            dir=tmp_path,
            metadata={"model": asdict(model), "model_digest": model.digest},
        )
        try:
            wb.log(observation_data(body.reset(Scene(id="test", instruction="touch"))))
            run.log(
                observation_data(
                    body.step(
                        Action(np.zeros(body.info.action_space.shape))
                    ).observation
                )
            )
        finally:
            run.finish()
    saved = [observation_from_data(record.data) for record in wb.read_records(run.path)]
    assert_observation(saved[0], observation())
    assert_observation(saved[1], observation(3.0))
    metadata = wb.read_metadata(run.path)["metadata"]["user"]
    assert (
        metadata["model_digest"] == model.digest
        and metadata["model"]["urdf"] == model.urdf
    )


def test_adapter_snapshot_is_owned_by_log(tmp_path):
    source = observation()
    run = wb.init(dir=tmp_path)
    try:
        wb.log(observation_data(source))
        source.state["depth"][:] = 0
        source.extra["sensors"]["wrench"]["frame_id"] = "changed"
    finally:
        run.finish()
    assert_observation(
        observation_from_data(next(wb.read_records(run.path)).data), observation()
    )


def test_adapter_rejects_wrong_input_without_changing_core_format():
    with pytest.raises(TypeError, match="Observation"):
        observation_data({"score": 1})
    with pytest.raises(ValueError, match="fields"):
        observation_from_data({"score": 1})


def test_inspect_episode_uses_current_body_policy_and_stop(tmp_path):
    from inspect_robots.policy import PolicyConfig, PolicyInfo
    from inspect_robots.types import ActionChunk
    from lia_workbench.integrations.inspect import episode

    class Hold:
        def __init__(self, body):
            self.info = PolicyInfo(
                "hold", body.info.action_space, body.info.observation_space
            )
            self.config = PolicyConfig()

        def reset(self, scene):
            pass

        def act(self, observation):
            return ActionChunk([Action(observation.state["joint_pos"])])

    body = MockEmbodiment()
    run = wb.init(dir=tmp_path)
    try:
        with episode(lambda: body, Hold, Scene("hold", "Hold"), max_steps=2) as records:
            for record in records:
                wb.log(record)
    finally:
        run.finish()
    data = [record.data for record in wb.read_records(run.path)]
    assert [record["event"] for record in data] == [
        "reset",
        "step",
        "step",
        "episode_end",
        "stop",
    ]
    assert (
        data[-2]["truncated"] is True and data[-2]["termination_reason"] == "max_steps"
    )
    assert data[-1]["confirmed"] is True


@pytest.mark.parametrize("cancel_at", ["connect", "reset", "inference", "approval"])
def test_execution_cancellation_prevents_further_robot_commands(
    tmp_path, monkeypatch, cancel_at
):
    import multiprocessing
    import threading
    from inspect_robots.policy import PolicyConfig, PolicyInfo
    from inspect_robots.types import ActionChunk
    import lia_workbench.execution as execution
    from lia_workbench.history import History
    from lia_workbench.integrations.inspect import episode

    start, stop = threading.Event(), threading.Event()
    commands = []

    class Body(MockEmbodiment):
        def reset(self, scene, *, seed=None):
            commands.append("reset")
            return super().reset(scene, seed=seed)

        def step(self, action):
            commands.append("step")
            return super().step(action)

        def stop(self):
            commands.append("stop")
            return super().stop()

    class Policy:
        def __init__(self, body):
            self.info = PolicyInfo(
                "hold", body.info.action_space, body.info.observation_space
            )
            self.config = PolicyConfig()
            if cancel_at == "connect":
                stop.set()

        def reset(self, scene):
            if cancel_at == "reset":
                stop.set()

        def act(self, observation):
            if cancel_at == "inference":
                stop.set()
            return ActionChunk([Action(observation.state["joint_pos"])])

    class Approver:
        def review(self, action, store):
            if cancel_at == "approval":
                stop.set()
            return action

    body = Body()
    monkeypatch.setattr(
        execution,
        "_factory",
        lambda *args: lambda config: episode(
            lambda: body, Policy, Scene("cancel", "hold"), approver=Approver()
        ),
    )
    reader, writer = multiprocessing.Pipe(duplex=False)
    start.set()
    try:
        execution._worker(
            str(tmp_path), "hold", {}, "test", "cancel", start, stop, writer, None, 1
        )
    finally:
        reader.close()
    assert "step" not in commands
    if cancel_at in ("connect", "reset"):
        assert "reset" not in commands
    assert "stop" in commands
    item = History(tmp_path).list()["items"][0]
    assert item["execution"]["phase"] == "cancelled"
    assert item["execution"]["cleanup_complete"] is True
    assert not any(
        record.data.get("event") == "episode_end"
        for record in wb.read_records(History(tmp_path).file(item["id"]))
    )


def test_packaged_remote_experiment_runs_against_isolated_mock(tmp_path):
    import time
    from lia_workbench.execution import Execution
    from lia_workbench.history import History

    with EmbodimentServer(
        MockEmbodiment(), robot_id="test", endpoint=f"unix://{tmp_path}/body.sock"
    ) as server:
        execution = Execution(
            tmp_path / "runs",
            "remote_hold",
            config={"robot_id": "test", "endpoint": server.endpoint, "steps": 2},
        )
        try:
            execution.setup()
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                status = execution.status()
                if status["phase"] == "ready":
                    execution.start()
                if status["phase"] in ("finished", "failed", "lost"):
                    break
                time.sleep(0.02)
            assert status["phase"] == "finished", status
            assert status["cleanup_complete"] is True
        finally:
            execution.close()
    history = History(tmp_path / "runs")
    records = list(wb.read_records(history.file(status["run_id"])))
    assert [record.data["event"] for record in records] == [
        "reset",
        "step",
        "step",
        "episode_end",
        "stop",
    ]
    assert records[-2].data["termination_reason"] == "max_steps"
    assert records[-1].data["confirmed"] is True

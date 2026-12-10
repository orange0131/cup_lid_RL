import threading
import time

import numpy as np
import pytest
from openpi_client import msgpack_numpy as wire
from websockets.sync.client import connect

from single_franka.actor_stream import ActorStream


def observation(value=0):
    return {
        "observation/state": np.full(58, value, np.float32),
        "observation/image": np.full((224, 224, 3), value, np.uint8),
        "observation/wrist_image": np.full((224, 224, 3), value, np.uint8),
    }


@pytest.fixture
def actor():
    epoch = dict(episode_id="episode", policy_version=0, policy_run_id="run")
    entered, release = threading.Event(), threading.Event()
    calls = []

    class Policy:
        last_rtc_info = dict(protocol=1)
        primed = False

        def __call__(self, observation, *, rtc_context):
            if not self.primed:
                self.primed = True
                return np.zeros((50, 29), np.float32)
            calls.append(threading.get_ident())
            entered.set()
            assert release.wait(2)
            latest, stamp = stream.latest_observation()
            self.last_rtc_info = dict(protocol=1, editor_source_state_time_s=stamp)
            return np.tile(latest["observation/state"][:29], (50, 1))

    stream = ActorStream(Policy(), {}, lambda: epoch)
    try:
        yield stream, epoch, entered, release, calls
    finally:
        release.set()
        stream.close()


def connection(stream, epoch):
    ws = connect(f"ws://127.0.0.1:{stream.port}", close_timeout=1)
    ws.send(
        wire.packb(
            dict(
                kind="hello",
                protocol=1,
                contract={},
                epoch=epoch,
                observation=observation(),
                source_state_time_s=10.0,
            )
        )
    )
    assert wire.unpackb(ws.recv())["kind"] == "ready"
    return ws


def infer(epoch, name="request"):
    return dict(
        kind="infer",
        epoch=epoch,
        request=dict(
            request_id=name,
            observation=observation(),
            rtc_context=dict(protocol=1, has_previous=False, source_state_time_s=10.0),
        ),
    )


def test_gpu_install_and_inference_share_worker_and_latest_frames_do_not_block(actor):
    stream, epoch, entered, release, calls = actor
    worker = stream.execute(threading.get_ident)
    with connection(stream, epoch) as ws:
        ws.send(wire.packb(infer(epoch)))
        assert entered.wait(1)
        ws.send(
            wire.packb(
                dict(
                    kind="observation",
                    epoch=epoch,
                    observation=observation(7),
                    source_state_time_s=10.1,
                )
            )
        )
        deadline = time.monotonic() + 1
        while stream.latest_observation()[1] < 10.1 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert stream.latest_observation()[1] == 10.1
        ws.send(
            wire.packb(
                dict(
                    kind="state",
                    epoch=epoch,
                    observation={"observation/state": np.full(58, 8, np.float32)},
                    source_state_time_s=10.2,
                )
            )
        )
        deadline = time.monotonic() + 1
        while stream.latest_observation()[1] < 10.2 and time.monotonic() < deadline:
            time.sleep(0.001)
        latest, stamp = stream.latest_observation()
        assert stamp == 10.2
        np.testing.assert_array_equal(latest["observation/image"], 7)
        with pytest.raises(RuntimeError, match="during a stream episode"):
            stream.execute(lambda: None)
        release.set()
        reply = wire.unpackb(ws.recv())
        assert reply["kind"] == "result" and reply["epoch"] == epoch
        np.testing.assert_array_equal(reply["actions"], 8.0)
        assert calls == [worker]


def test_concurrent_inference_closes_session_without_executing_second_request(actor):
    stream, epoch, entered, release, calls = actor
    with connection(stream, epoch) as ws:
        ws.send(wire.packb(infer(epoch)))
        assert entered.wait(1)
        ws.send(wire.packb(infer(epoch, "another")))
        response = wire.unpackb(ws.recv())
        assert response["kind"] == "error"
        assert "concurrent" in response["message"]
        release.set()
    assert len(calls) == 1


def test_old_episode_or_policy_cannot_open_stream(actor):
    stream, epoch, _, _, calls = actor
    with connect(f"ws://127.0.0.1:{stream.port}", close_timeout=1) as ws:
        ws.send(
            wire.packb(
                dict(
                    kind="hello",
                    protocol=1,
                    contract={},
                    epoch={**epoch, "policy_version": -1},
                    observation=observation(),
                    source_state_time_s=10.0,
                )
            )
        )
        response = wire.unpackb(ws.recv())
        assert response["kind"] == "error" and "mismatch" in response["message"]
    assert not calls


def test_cached_image_source_time_is_preserved_across_state_updates(actor):
    stream, _, _, _, _ = actor
    stream._snapshot(
        dict(
            observation=observation(), source_state_time_s=10.0, source_image_time_s=9.8
        )
    )
    stream._snapshot(
        dict(
            observation={"observation/state": np.ones(58)},
            source_state_time_s=10.4,
            source_image_time_s=10.4,
        ),
        state_only=True,
    )
    with pytest.raises(TimeoutError, match="images are stale"):
        stream.latest_observation()

import threading
import time

import numpy as np
import pytest
from websockets.sync.server import serve

from lia_policies.pi05_single_franka.expo_stream import ExpoStream
from lia_policies.pi05_single_franka.expo_transport import ExpoInferenceMailbox
from lia_policies.pi05_single_franka.transport import packb, unpackb


@pytest.fixture
def stream_pair():
    epoch = dict(episode_id="episode", policy_version=0, policy_run_id="run")
    pixels = np.random.default_rng(7).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    rows, frames, connections = [], [], []
    options = dict(bad=None, drop=False, delay=0.12)
    count = 0

    def observation():
        nonlocal count
        count += 1
        return dict(
            source_state_time_s=10 + count * 0.01,
            observation={
                "observation/state": np.full(58, count, np.float32),
                "observation/image": pixels,
                "observation/wrist_image": pixels,
            },
        )

    def handler(ws):
        connections.append(ws)
        hello = unpackb(ws.recv())
        np.testing.assert_array_equal(hello["observation"]["observation/image"], pixels)
        ws.send(
            packb(
                dict(
                    kind="ready",
                    protocol=1,
                    epoch=epoch,
                    image_codec=hello["image_codec"],
                )
            )
        )
        jobs = []

        def reply(request):
            time.sleep(options["delay"])
            context = request["rtc_context"]
            actions = np.asarray(context["reference_actions"]).copy()
            info = dict(
                protocol=1,
                algorithm="trained_clean_prefix",
                guided=True,
                conditioned=True,
                prefix_length=10,
                delay_steps=10,
                overlap_steps=40,
                source_inference_id="old",
                source_state_time_s=10.0,
            )
            response = dict(
                kind="result",
                epoch=epoch,
                request_id=request["request_id"],
                actions=actions,
                rtc_guidance=info,
                timing=dict(server_inference_s=0.12),
            )
            if options["bad"] == "request":
                response["request_id"] = "other"
            elif options["bad"] == "epoch":
                response["epoch"] = {**epoch, "episode_id": "old"}
            elif options["bad"] == "prefix":
                response["actions"][0, 28] += 0.01
            try:
                ws.send(packb(response))
            except Exception:
                pass

        try:
            for raw in ws:
                message = unpackb(raw)
                if message["kind"] == "infer":
                    rows.append(message["request"])
                    if options["drop"]:
                        ws.close()
                        return
                    thread = threading.Thread(target=reply, args=(message["request"],))
                    jobs.append(thread)
                    thread.start()
                else:
                    frames.append(message)
        finally:
            for thread in jobs:
                thread.join(2)

    server = serve(handler, "127.0.0.1", 0, close_timeout=1)
    listener = threading.Thread(target=server.serve_forever, daemon=True)
    listener.start()
    box = ExpoInferenceMailbox(
        dict(
            contract=dict(physical_action_dim=29),
            rtc_guidance_protocol=1,
            rtc_prefix_protocol=1,
        )
    )
    reference = np.ones((50, 29), np.float32)
    box.context_provider = lambda *args: dict(
        protocol=1,
        has_previous=True,
        delay_steps=10,
        overlap_steps=40,
        source_inference_id="old",
        reference_actions=reference,
    )
    timings = []
    stream = ExpoStream(
        f"ws://127.0.0.1:{server.socket.getsockname()[1]}",
        box,
        {},
        epoch,
        observation,
        log=timings.append,
    )
    try:
        yield box, stream, observation, rows, frames, connections, timings, options
    finally:
        stream.close()
        server.shutdown()
        listener.join(2)


def test_duplex_stream_preserves_rgb_and_prefix_and_refreshes_while_gpu_runs(
    stream_pair,
):
    box, _, observation, rows, frames, connections, timings, _ = stream_pair
    for _ in range(3):
        result = box.infer_with_context(
            observation()["observation"], dict(source_state_time_s=10.0)
        )
        np.testing.assert_array_equal(result["actions"], 1.0)
    assert len(rows) == 3 and len(connections) == 1
    assert len(frames) >= 3
    assert frames[-1]["source_state_time_s"] > frames[0]["source_state_time_s"]
    assert all(row["event"] == "expo_stream_timing" for row in timings)


@pytest.mark.parametrize("bad", ["request", "epoch", "prefix", "disconnect"])
def test_stream_failure_cancels_pending_inference_and_never_reconnects(
    stream_pair, bad
):
    box, _, observation, rows, _, connections, _, options = stream_pair
    options["bad"] = bad
    options["drop"] = bad == "disconnect"
    errors = []

    def infer():
        try:
            box.infer_with_context(
                observation()["observation"], dict(source_state_time_s=10.0)
            )
        except RuntimeError as error:
            errors.append(str(error))

    worker = threading.Thread(target=infer)
    worker.start()
    worker.join(3)
    assert not worker.is_alive() and errors and box.closed
    assert len(rows) == len(connections) == 1


def test_stream_close_wakes_inference_without_waiting_for_remote_reply(stream_pair):
    box, stream, observation, _, _, _, _, options = stream_pair
    options["delay"] = 1
    errors = []

    def infer():
        try:
            box.infer_with_context(
                observation()["observation"], dict(source_state_time_s=10.0)
            )
        except RuntimeError as error:
            errors.append(str(error))

    worker = threading.Thread(target=infer)
    worker.start()
    with box.condition:
        assert box.condition.wait_for(lambda: box.pending is not None, timeout=1)
    stream.close()
    worker.join(1)
    assert not worker.is_alive() and errors

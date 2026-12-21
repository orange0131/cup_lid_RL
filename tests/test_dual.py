import ast
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import numpy as np
import pytest

from dual.inputs import transition
from dual.handoff import Handoff
from dual.replay import transitions
from dual.editor import Actor
from dual.replay import PROMPTS, review
from dual.setup import IDENTITY
from deploy.fr3_sharpa_runtime import config
from deploy.fr3_sharpa_runtime.model_loader import checkpoint_contract
from deploy.fr3_sharpa_runtime.rtc_stream import RTCTimeline
from deploy.fr3_sharpa_control.plan import DeploymentSettings


def metadata():
    obj = checkpoint_contract()
    obj.update(
        warmed_up=True,
        rtc_warmed_up=True,
        rtc_supported=True,
        rtc_action_dim=58,
        rtc_warmed_prefix_lengths=list(range(11)),
        rtc_protocol_version=1,
        rtc_algorithm="trained_prefix_conditioning",
        dual_policy="base",
    )
    return obj


def test_binding():
    meta = metadata()
    config.validate_policy_metadata(meta)
    for k in (
        "checkpoint",
        "checkpoint_manifest_sha256",
        "normalization_sha256",
        "dual_policy",
        "camera_mapping",
    ):
        with pytest.raises(ValueError):
            config.validate_policy_metadata(dict(meta, **{k: "invalid"}))
    settings = json.loads(Path(".deployment/control_last.json").read_text())
    plan = DeploymentSettings(**settings).plan()
    assert plan["port"] == 19769 and plan["home_label"] == "yaocha"
    for k, v in (("mode", "serial"), ("record", False), ("camera_policy", "exclusive")):
        with pytest.raises(ValueError):
            DeploymentSettings(**{**settings, k: v}).plan()


def test_takeover_and_resume():
    stream = RTCTimeline(np.ones((50, 58), np.float32), 0, 1)
    stream.snapshot(0.1, delay_steps=10, schedule="exp", weight=5.0, hard_prefix=True)
    state = np.zeros(58, np.float32)
    inp = SimpleNamespace(mode="policy")
    events = iter(["A", "A", "C", None])

    def tick(*args):
        inp.mode = transition(inp.mode, next(events))
        return state if inp.mode != "policy" else None

    inp.tick = tick
    h = Handoff(inp)
    for i, expected in enumerate(["human", "hold", "resume"]):
        assert np.all(h.choose(stream, 0.2 + i, state, state) == 0)
        assert not h.accepts(0) and stream.pending is None and inp.mode == expected
    assert not h.resume(0)
    assert h.resume(1)
    assert not h.accepts(0) and h.accepts(1)
    assert not h.choose(stream, 2.3, state, state).any()
    assert transition("human", "B") == transition("end", "C") == "end"


def episode(path, assisted=True):
    path.mkdir()
    trace = path / "logs/rtc-123"
    trace.mkdir(parents=True)

    def write(file, **data):
        (path / file).write_text(json.dumps(data))

    write("ui_status.json", phase="finished", running=False)
    write("model_metadata.json", train_rtc={"record_sha256": IDENTITY}, dual_policy="base")
    write("recording.json", status="COMPLETE")
    write("logs/shutdown-test.json", status="PASS")
    write("logs/rtc-123/run.json", status="COMPLETE", completion="pedal_b")
    with (trace / "control.jsonl").open("w") as f:
        sources = ["policy"] * 55 + ["end"]
        if assisted:
            sources[3:6] = ["human", "hold", "resume"]
        for i, source in enumerate(sources):
            print(
                json.dumps(
                    dict(
                        event="frame",
                        source=source,
                        prompt=PROMPTS[0],
                        measured=[0.0] * 58,
                        command=[0.01] * 58,
                        target_ros_stamp_ns=1 + i * 33333333,
                    )
                ),
                file=f,
            )


@pytest.mark.parametrize("assisted", [False, True])
def test_review_rgb(tmp_path, monkeypatch, assisted):
    from dual import images
    import cv2

    path, dest = tmp_path / "episode", tmp_path / "accepted"
    episode(path, assisted)
    frames = [
        cv2.imencode(".jpg", np.full((224, 224, 3), v, np.uint8))[1].tobytes() for v in (30, 60, 90)
    ]

    def events(path):
        for i in range(56):
            for cam, frame in enumerate(frames):
                yield 1 + i * 33333333, cam, frame

    monkeypatch.setattr(images, "events", events)
    assert review(path, "discard", dest) is None and not dest.exists()
    file = review(path, "success", dest)
    with pytest.raises(FileExistsError):
        review(path, "failure", dest)
    (path / "logs/shutdown-test.json").write_text('{"status":"PENDING"}')
    with pytest.raises(ValueError):
        review(path, "success", dest)
    batch = list(transitions(file))
    assert len(batch) == (53 if assisted else 55)
    assert batch[-1]["rewards"] == 1 and batch[-1]["dones"]
    assert any(step["is_hil"] for step in batch) == assisted
    assert all(step["vla_eligible"] == (not assisted) for step in batch)
    assert batch[0]["observations"]["observation/right_wrist_image"][0, 0, 0] == 90


def test_stale_rgb():
    from dual.images import align

    with pytest.raises(ValueError):
        list(align([1, 200000002], [(1, i, b"rgb") for i in range(3)]))


def test_expo_rtc_adapter():
    from openpi_client import rtc

    actions = np.ones((50, 58), np.float32)
    stream = RTCTimeline(actions, 0, 1)
    ctx = stream.snapshot(0.31, delay_steps=10, schedule="exp", weight=5.0, hard_prefix=True)
    assert len(ctx["previous_actions"]) < 50

    def policy(obs, rtc_context):
        assert rtc_context["delay_steps"] == 10
        assert rtc_context["reference_actions"].shape == (50, 58)
        return actions.copy()

    result = Actor(policy).infer({}, ctx)
    rtc.validate_receipt(result["rtc"], ctx)
    with pytest.raises(AssertionError):
        Actor(lambda *a, **kw: actions + 1).infer({}, ctx)


def test_dual_inputs():
    from dual.model import Inputs, DELTA, FIELDS, CAMERAS, contract

    contract(config.CHECKPOINT)
    data = {
        "observation/state": np.arange(58),
        "prompt": PROMPTS[1],
        "actions": np.ones((50, 58)),
        **{k: np.full((3, 4, 3), i, np.uint8) for i, k in enumerate(FIELDS)},
    }
    result = Inputs()(data)
    assert np.flatnonzero(DELTA).tolist() == list(range(7)) + list(range(29, 36))
    assert all(result["image_mask"].values())
    assert [int(result["image"][k][0, 0, 0]) for k in CAMERAS] == [0, 1, 2]
    with pytest.raises(ValueError):
        Inputs()({**data, "actions": np.ones((50, 29))})


def test_loopback(monkeypatch):
    from websockets.sync.server import serve
    from websockets.exceptions import ConnectionClosedOK
    from openpi_client import msgpack_numpy, rtc
    from dual import check

    def handler(ws):
        pack = msgpack_numpy.Packer().pack
        ws.send(pack(metadata()))
        try:
            obs, ctx = rtc.unwrap_request(msgpack_numpy.unpackb(ws.recv(timeout=2)))
        except ConnectionClosedOK:
            return
        assert obs["observation/image"].shape == (400, 640, 3)
        result = dict(actions=np.zeros((50, 58), np.float32))
        if ctx is not None:
            result["rtc"] = rtc.make_receipt(ctx)
        ws.send(pack(result))

    with serve(handler, "127.0.0.1", 0, compression=None, max_size=None) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cls = check.SharpaRuntime
        monkeypatch.setattr(
            check,
            "SharpaRuntime",
            lambda **kw: cls(f"ws://127.0.0.1:{server.socket.getsockname()[1]}", **kw),
        )
        try:
            check.probe()
        finally:
            server.shutdown()
            thread.join(3)


def test_pedal_mapping_and_pair_validity():
    from dual.inputs import Inputs
    from dual.pedal import Pedal

    pedal = Pedal.__new__(Pedal)
    pedal.process = True
    pedal.pending = b""
    assert list(pedal.decode(b"key press   38\nkey rele")) == [(30, True)]
    assert list(pedal.decode(b"ase 38\nkey press 56\nkey press 54\n")) == [
        (30, False),
        (48, True),
        (46, True),
    ]
    inp = Inputs.__new__(Inputs)
    inp.keypoints = {"left": {}}
    inp.waiting = {"left": {}}
    inp.hands = {}
    stamp = SimpleNamespace(sec=1, nanosec=1)
    msg = SimpleNamespace(header=SimpleNamespace(stamp=stamp))
    inp.pair("left", msg, inp.waiting, ("joints", [1]))
    assert not inp.hands
    inp.pair("left", msg, inp.keypoints, True)
    assert inp.hands["left"] == (1000000001, "joints", [1])
    stamp.nanosec = 2
    inp.pair("left", msg, inp.keypoints, False)
    inp.pair("left", msg, inp.waiting, ("joints", [1]))
    assert not inp.hands


def test_worker_rollout(tmp_path):
    from deploy.fr3_sharpa_runtime.rtc_runtime import run_rtc

    # Check requests against the real worker's admission guard without importing ROS.
    worker = Path(config.__file__).with_name("sdk_direct_motion_ros.py")
    (allowed,) = (
        ast.literal_eval(expr.comparators[0])
        for expr in ast.walk(ast.parse(worker.read_text()))
        if isinstance(expr, ast.Compare)
        and isinstance(expr.left, ast.Name)
        and expr.left.id == "operation"
        and isinstance(expr.ops[0], ast.NotIn)
    )

    args = SimpleNamespace(
        rtc_initial_delay_steps=10,
        rtc_delay_buffer_size=10,
        rtc_prefix_attention_schedule="exp",
        rtc_max_guidance_weight=5.0,
        execution_trace_dir=tmp_path,
        train_rtc=True,
        prediction_clip_rad=None,
        execute_speed_scale=1.0,
        prepare_speed_rad_s=0.03,
        num_chunks=0,
        execute_steps=6,
    )
    owners = iter(["human", "hold", "resume", "end"])
    calls = []

    def request(req):
        op = req["operation"]
        if calls:
            assert op in allowed
        calls.append(op)
        if op == "stream_status":
            return dict(owner=next(owners), epoch=1)

    result = run_rtc(
        None,
        None,
        SimpleNamespace(request=request),
        (metadata(), np.zeros((50, 58)), None),
        {"prompt": PROMPTS[0], "observation/state": np.zeros(58)},
        args,
        sleep=lambda _: None,
    )
    assert result["completion"] == "pedal_b"
    assert calls.count("resume_policy") == 1 and calls[-1] == "stream_stop"


def test_local_batch_progress(tmp_path):
    from dual.replay import collection_progress

    (tmp_path / "unfinished.npz").touch()
    for i in range(21):
        assert f"已凑齐 {i // 10} 批，下一批 {i % 10}/10 轮" in collection_progress(tmp_path)
        (tmp_path / f"{i:064x}.npz").touch()

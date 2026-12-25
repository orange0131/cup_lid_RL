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
    for i, expected in enumerate(["hold", "human", "resume"]):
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
    write("logs/shutdown-test.json", status="PASS", hands={side:dict(confirmed_disabled=True,last_enabled=False) for side in ("left","right")})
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
    numbered = tmp_path / "按轮次"
    assert not numbered.exists()
    file = review(path, "success", dest)
    (alias,) = (numbered / "训练包").glob("第0001轮_*.npz")
    assert alias.resolve() == file
    assert (numbered / "采集包" / alias.stem).resolve() == path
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


def test_missing_glove_target_blocks_takeover():
    from dual.inputs import Inputs

    inp = Inputs.__new__(Inputs)
    inp.reader = SimpleNamespace(
        sample=lambda: SimpleNamespace(activations={"left": True, "right": True})
    )
    inp.hands = {"left": (1,)}
    with pytest.raises(RuntimeError, match="Missing paired Manus.*right"):
        inp.read()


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


@pytest.mark.parametrize("home", [False, True])
def test_worker_rollout(tmp_path, home):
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
            owner = next(owners)
            return dict(owner=owner, epoch=1, home_requested=home and owner=="end")
        if op == "stream_stop":
            assert req["return_home"] is home
            return dict(home_completed=home)

    result = run_rtc(
        None,
        None,
        SimpleNamespace(request=request),
        (metadata(), np.zeros((50, 58)), None),
        {"prompt": PROMPTS[0], "observation/state": np.zeros(58)},
        args,
        sleep=lambda _: None,
    )
    assert result["completion"] == ("pedal_home" if home else "pedal_b")
    assert calls.count("resume_policy") == 1 and calls[-1] == "stream_stop"


def test_local_batch_progress(tmp_path):
    from dual.replay import collection_progress

    (tmp_path / "unfinished.npz").touch()
    for i in range(21):
        assert f"已凑齐 {i // 10} 批，下一批 {i % 10}/10 轮" in collection_progress(tmp_path)
        (tmp_path / f"{i:064x}.npz").touch()


def jev_result(progress="success", p=0.9):
    return dict(
        answers=dict(progress=dict(type="choice", choice=progress, probabilities={progress: p}))
    )


@pytest.mark.parametrize(
    "progress,p,expected",
    [
        ("success", 0.8, "success"),
        ("large_only", 0.91, "large_only"),
        ("failure", 1, "failure"),
        ("unknown", 1, None),
        ("success", 0.79, None),
    ],
)
def test_jev_decisions(progress, p, expected):
    from dual.jev import parse

    assert parse(jev_result(progress, p))["suggestion"] == expected


@pytest.mark.parametrize("p", [True, -1, 1.1, float("nan"), "1", None])
def test_jev_invalid_probability(p):
    from dual.jev import parse

    with pytest.raises(ValueError):
        parse(jev_result(p=p))


def test_lid_boundary(tmp_path, monkeypatch):
    from dual import images, jev
    from dual.replay import lid_length, frames
    import cv2

    assert lid_length([0, 0, 1, 0, 2]) == 2
    with pytest.raises(ValueError):
        lid_length([1, 0])
    path, dest = tmp_path / "episode", tmp_path / "accepted"
    episode(path, assisted=False)
    controls = path / "logs/rtc-123/control.jsonl"
    rows = [json.loads(line) for line in controls.read_text().splitlines()]
    for i in range(34, len(rows)):
        rows[i].update(prompt=PROMPTS[1 if i < 50 else 2], source="human")
    with pytest.raises(ValueError):
        frames(rows[34:])
    controls.write_text("".join(json.dumps(r) + "\n" for r in rows))
    jpeg = cv2.imencode(".jpg", np.zeros((224, 224, 3), np.uint8))[1].tobytes()
    monkeypatch.setattr(
        images,
        "events",
        lambda _: ((r["target_ros_stamp_ns"], cam, jpeg) for r in rows for cam in range(3)),
    )
    file = review(path, "success", dest)
    with np.load(file, allow_pickle=False) as archive:
        data = dict(archive)
    assert len(data["x"]) == len(data["rgb_indices"]) == 34
    assert data["stamp"][-1] == rows[33]["target_ros_stamp_ns"]
    assert not data["assisted"]
    batch = list(transitions(file))
    assert len(batch) == 34 and batch[-1]["rewards"] == 1 and batch[-1]["dones"]
    assert all(t["vla_eligible"] and t["observations"]["prompt"] == PROMPTS[0] for t in batch)
    data["x"][-1, 58:] = [0, 1, 0]
    with pytest.raises(ValueError, match="lid-stage"):
        jev.payload(data)
    np.savez(file, **data)
    with pytest.raises(ValueError, match="lid-stage"):
        list(transitions(file))


@pytest.mark.parametrize(
    "outcome,expected",
    [("success", 1.0), ("large_only", 0.25), ("failure", -0.25), ("drop", -0.65), ("spill", -1.0)],
)
def test_jev_review(tmp_path, monkeypatch, outcome, expected):
    from dual import images, jev
    import base64
    import cv2

    path, dest = tmp_path / "episode", tmp_path / "accepted"
    episode(path, assisted=False)
    jpeg = cv2.imencode(".jpg", np.full((224, 224, 3), 10, np.uint8))[1].tobytes()
    monkeypatch.setattr(
        images,
        "events",
        lambda _: ((1 + i * 33333333, cam, jpeg) for i in range(56) for cam in range(3)),
    )
    monkeypatch.setattr(jev, "LOCAL", tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def post(body, key):
        assert key == "fixture-only"
        req = json.loads(body)
        assert set(req["questions"]) == {"progress"}
        assert set(req["assets"]) == {"before_left", "final_front", "final_left", "final_right"}
        assert not any(w in str(req).lower() for w in ["shake the tea", "return both hands"])
        for ref in req["assets"]:
            buf = base64.b64decode(req["assets"][ref]["data_base64"])
            assert cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR).shape == (
                280,
                280,
                3,
            )
        assert b"fixture-only" not in body
        if outcome in ("drop", "spill"):
            return jev_result("unknown")
        return jev_result(progress=outcome)

    monkeypatch.setattr(jev, "post", post)
    monkeypatch.setattr("builtins.input", lambda _: "0")
    assert review(path, "jev", dest) is None and not dest.exists()
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-only")
    assert review(path, "jev", dest) is None and not dest.exists()
    monkeypatch.setattr("builtins.input", lambda _: {"drop": "4", "spill": "5"}.get(outcome, "1"))
    file = review(path, "jev", dest)
    with np.load(file, allow_pickle=False) as archive:
        data = dict(archive)
        assert data["outcome"].item() == outcome
        assert json.loads(data["jev"].item())["suggestion"] == (
            None if outcome in ("drop", "spill") else outcome
        )
    batch = list(transitions(file))
    assert batch[0]["observations"]["observation/image"].shape == (224, 224, 3)
    assert batch[-1]["rewards"] == expected and not any(t["rewards"] for t in batch[:-1])
    assert all(t["vla_eligible"] == t["is_success"] == (outcome == "success") for t in batch)
    data["reward"] = 2.0
    np.savez(file, **data)
    with pytest.raises(ValueError, match="Inconsistent"):
        list(transitions(file))
    for k in ("outcome", "reward_version", "jev"):
        del data[k]
    data["reward"] = 0.0
    np.savez(file, **data)
    with pytest.raises(ValueError, match="Inconsistent"):
        list(transitions(file))


def test_human_override(monkeypatch):
    from dual import jev

    responses = iter(["", "bad", "2", "5", "2", "1", "2", "0"])
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    assert jev.confirm(jev.parse(jev_result())) == "spill"
    assert jev.confirm(jev.parse(jev_result("failure"))) == "success"
    assert jev.confirm(jev.parse(jev_result("unknown"))) == "large_only"

    def offline(_):
        raise RuntimeError("offline")

    monkeypatch.setattr(jev, "assess", offline)
    result, info = jev.human_review({})
    assert result is None and info["suggestion"] is None


def test_watch_only_new_finished_once(tmp_path):
    import time
    from dual.replay import finished_episodes

    paths = [tmp_path / "2026-12-22" / str(i) for i in range(4)]
    for p in paths:
        p.mkdir(parents=True)

    def write(index, phase, running):
        (paths[index] / "ui_status.json").write_text(json.dumps(dict(phase=phase, running=running)))

    write(0, "finished", False)
    started = (paths[0] / "ui_status.json").stat().st_mtime_ns + 1
    time.sleep(0.01)
    write(1, "running", True)
    write(2, "failed", False)
    write(3, "finished", False)
    seen = set()
    assert list(finished_episodes(tmp_path, started, seen)) == [paths[3]]
    write(1, "finished", False)
    assert list(finished_episodes(tmp_path, started, seen)) == [paths[1]]
    assert list(finished_episodes(tmp_path, started, seen)) == []


def test_gello_reacquire_before_rtc_and_latch_after():
    from dual.gello import State, record, READY_FRAMES

    cfg = SimpleNamespace(stale_timeout=0.25, max_joint_jump=0.35)
    state = State()
    q = np.arange(7, dtype=float)
    record(state, q, 1, cfg)
    record(state, q, 1.277, cfg)
    assert state.consecutive == 1
    record(state, q, 1.304, cfg)
    record(state, q, 1.331, cfg)
    assert state.consecutive == READY_FRAMES
    state.armed = True
    with pytest.raises(RuntimeError, match="stale"):
        record(state, q, 1.585, cfg)
    assert state.stamp == 1.331 and state.frames == 4


def test_gello_wrap_and_joint_jump():
    from dual.gello import State, record

    cfg = SimpleNamespace(stale_timeout=0.25, max_joint_jump=0.35)
    state = State()
    record(state, np.full(7, np.pi - .01), 1, cfg)
    record(state, np.full(7, -np.pi + .01), 1.03, cfg)
    np.testing.assert_allclose(state.q, np.pi + .01)
    with pytest.raises(RuntimeError, match="jump"):
        record(state, np.zeros(7), 1.06, cfg)
    assert state.frames == 2


def test_gello_rejects_dead_or_stale_side(monkeypatch):
    from dual import gello

    leaders = gello.Leaders.__new__(gello.Leaders)
    leaders.cfg = SimpleNamespace(stale_timeout=.25)
    ctx = gello.mp.get_context("spawn")
    leaders.states = {s: ctx.Value(gello.State) for s in gello.SIDES}
    leaders.workers = {s: SimpleNamespace(is_alive=lambda: True) for s in gello.SIDES}
    for v in leaders.states.values():
        v.stamp = 1
        v.consecutive = 2
    monkeypatch.setattr(gello.time, "monotonic", lambda: 1.1)
    with pytest.raises(RuntimeError, match="stabilized"):
        leaders.sample(arm=True)
    for v in leaders.states.values():
        v.consecutive = 3
    assert all(leaders.sample(arm=True).activations.values())
    leaders.states["left"].stamp = .84
    with pytest.raises(RuntimeError, match="left.*stale"):
        leaders.sample()
    leaders.workers["right"].is_alive = lambda: False
    with pytest.raises(RuntimeError, match="right.*exited"):
        leaders.sample()


def test_v4_repair_only_small_joint_violations():
    from dual.glove_limits import limit_positions

    schema = SimpleNamespace(
        names=("index", "middle", "thumb"), size=3, limits=((-0.174533, 1.3963),) * 3
    )
    q, clipped = limit_positions(schema.names, (-0.214, 0.7, 1.403), schema)
    assert clipped == ["index", "thumb"]
    assert q[1] == 0.7
    assert -0.174533 <= float(np.float32(q[0])) <= -0.17453
    assert 1.39629 < float(np.float32(q[2])) <= 1.3963
    for bad in (-0.225, 1.46, np.inf, np.nan):
        with pytest.raises(ValueError):
            limit_positions(schema.names, (bad, 0.0, 0.0), schema)
    with pytest.raises(ValueError):
        limit_positions(schema.names[::-1], (0.0, 0.0, 0.0), schema)


def right_inputs():
    from dual.inputs import Inputs
    from dual.pedal import Pedals

    inp = Inputs.__new__(Inputs)
    inp.pedal = Pedals.__new__(Pedals)
    inp.mode = "policy"
    inp.active_arms = set()
    inp.home_requested = False
    inp.bounds = np.tile([-1.5, 1.5], (22, 1))
    inp.transfer = None

    from dual.right_arm import TrackedArm

    class Relative:
        nominal_dt = 1 / 30
        max_target_velocity = 0.7
        joint_sensitivity = np.ones(7)

        def reset(self):
            self.anchor = None

        def update(self, leader, enabled, feedback, *, now, engage_target):
            if self.anchor is None:
                self.anchor = (leader.copy(), engage_target.copy())
            return self.anchor[1] + (leader - self.anchor[0]) * self.joint_sensitivity

    inp.maps = {"right": TrackedArm(Relative())}
    leader = np.zeros(7)
    glove = np.full(22, 0.6)
    inp.read = lambda: ({"right": leader}, {"right": glove})

    def keys(session="", arms=""):
        inp.pedal.session = SimpleNamespace(keys=lambda: iter(session))
        inp.pedal.arms = SimpleNamespace(keys=lambda: iter(arms))

    return inp, keys, leader, glove


def test_right_only_handoff_and_reclutch():
    inp, keys, leader, glove = right_inputs()
    q = np.zeros(58)
    q[:29] = 0.599
    measured = q.copy()
    measured[7:29] = 0
    q[36:] = -0.1834
    left = q[:29].copy()

    def tick(n, session="", arms=""):
        keys(session, arms)
        cmd = inp.tick(q, measured, n / 30)
        if cmd is not None:
            np.testing.assert_array_equal(cmd[:29], left)
            assert np.max(abs(cmd[36:] - q[36:])) <= 1 / 30 + 1e-8
            q[:] = cmd
        return cmd

    assert tick(0, arms="A") is None
    original = q.copy()
    tick(1, session="AA")
    assert inp.mode == "hold" and not inp.active_arms
    tick(2, arms="C")
    np.testing.assert_array_equal(q, original)
    tick(3, session="A", arms="C")
    assert inp.mode == "human" and not inp.active_arms
    np.testing.assert_array_equal(q, original)
    leader += 0.25
    tick(4, arms="A")
    assert not inp.active_arms and q[29] == 0
    tick(5, arms="C")
    assert inp.active_arms == {"right"} and q[29] == 0
    leader += 0.01
    tick(6)
    assert q[29] == pytest.approx(0.01)
    tick(7, arms="C")
    leader += 0.3
    tick(8)
    assert q[29] == pytest.approx(0.01) and not inp.active_arms
    tick(9, arms="C")
    assert q[29] == pytest.approx(0.01) and inp.active_arms == {"right"}
    for i in range(10, 20):
        tick(i)
    assert max(abs(q[36:])) < 0.15
    for i in range(20, 65):
        measured[29:] = q[29:]
        tick(i)
    np.testing.assert_allclose(q[36:], glove)
    last = q.copy()
    tick(65, session="A")
    assert inp.mode == "hold" and not inp.active_arms
    glove[:] = -0.5
    leader += 0.3
    tick(66)
    tick(67, session="A")
    assert inp.mode == "human" and not inp.active_arms
    np.testing.assert_array_equal(q, last)
    tick(68, session="C")
    assert inp.mode == "resume" and not inp.active_arms
    np.testing.assert_array_equal(q, last)


def test_glove_follows_while_arm_waits_for_separate_press():
    inp, keys, leader, glove = right_inputs()
    q = np.zeros(58)
    glove.fill(0.05)
    keys("A")
    q = inp.tick(q, q, 0)
    q = inp.tick(q, q, 1)
    keys()
    for i in range(1, 25):
        leader += 0.01
        q = inp.tick(q, q, 1 + i / 30)
        assert not inp.active_arms
        np.testing.assert_array_equal(q[:36], np.zeros(36))
    np.testing.assert_allclose(q[36:], glove)
    keys(arms="C")
    np.testing.assert_array_equal(inp.tick(q, q, 2), q)
    assert inp.active_arms == {"right"}


def test_hold_does_not_read_and_stale_entry_needs_explicit_retry():
    inp, keys, leader, glove = right_inputs()
    read = inp.read
    calls = []

    def stale():
        calls.append(True)
        raise RuntimeError("Stale right Manus target")

    inp.read = stale
    q = np.zeros(58)
    keys("A")
    inp.tick(q, q, 0)
    assert not calls and inp.mode == "hold"
    inp.tick(q, q, 1)
    assert calls == [True] and inp.mode == "hold" and not inp.active_arms
    inp.read = read
    keys()
    inp.tick(q, q, 2)
    assert inp.mode == "hold"
    keys("A")
    inp.tick(q, q, 3)
    assert inp.mode == "human" and not inp.active_arms
    inp.read = stale
    keys()
    with pytest.raises(RuntimeError, match="Stale right"):
        inp.tick(q, q, 4)


@pytest.mark.parametrize(
    "joint,name", [(0, "left_fr3"), (29, "right_fr3"), (36, "right_sharpa")]
)
def test_tracking_guards_while_following(joint, name):
    inp, keys, _, _ = right_inputs()
    q = np.zeros(58)
    keys("A")
    inp.tick(q, q, 0)
    inp.tick(q, q, 1)
    keys(arms="C")
    q = inp.tick(q, q, 1.01)
    keys()
    feedback = q.copy()
    feedback[joint] = 0.2
    with pytest.raises(RuntimeError, match=name):
        inp.tick(q, feedback, 1.03)


def test_right_hand_contact_and_live_target():
    from dual.right_hand import RightHandTransfer

    q = np.zeros(22)
    measured = q.copy()
    bounds = np.tile([-1.5, 1.5], (22, 1))
    transfer = RightHandTransfer(q, measured, 0, bounds)
    for i in range(1, 80):
        q = transfer.update(q, measured, np.ones(22), i / 30)
        assert np.max(abs(q - measured)) < 0.15
    new = transfer.update(q, measured, -np.ones(22), 80 / 30)
    assert np.all(new < q) and np.max(q - new) <= 1 / 30 + 1e-8
    transfer = RightHandTransfer(q, measured - 0.2, 0, bounds)
    with pytest.raises(RuntimeError, match="grew"):
        transfer.update(q, measured - 0.4, measured, 0.07)


@pytest.mark.parametrize(
    "session,arms", [("B", ""), ("", "B"), ("B", "B"), ("AC", "B"), ("B", "AC")]
)
@pytest.mark.parametrize("mode", ["policy", "human", "hold", "resume"])
def test_middle_pedals_request_one_home(mode, session, arms):
    from dual.inputs import Inputs
    from dual.pedal import Pedals

    inp = Inputs.__new__(Inputs)
    inp.pedal = Pedals.__new__(Pedals)
    inp.mode = mode
    inp.home_requested = False
    inp.active_arms = {"left", "right"}
    previous = np.arange(58, dtype=np.float32) / 100
    for main_keys, arm_keys in [(session, arms), ("", ""), ("B", "B"), ("C", "A")]:
        inp.pedal.session = SimpleNamespace(keys=lambda: iter(main_keys))
        inp.pedal.arms = SimpleNamespace(keys=lambda: iter(arm_keys))
        command = inp.tick(previous, previous, 1)
        assert inp.mode == "end" and inp.home_requested and not inp.active_arms
        np.testing.assert_array_equal(command, previous)


def test_pedal_home_requires_recorder_stop(monkeypatch):
    from deploy.fr3_sharpa_control import recording
    from dual.episode_end import finish_recording_for_home

    gate = recording.RecordingGate("/fixture/socket")
    gate.started = True
    target = dict(
        operation="prepare",
        home_recovery=True,
        target=list(range(58)),
        home_label="shaketea14999",
    )
    with pytest.raises(RuntimeError, match="startup Home"):
        finish_recording_for_home(gate, None)
    monkeypatch.setattr(recording, "rpc", lambda *a, **k: {"active": True})
    with pytest.raises(RuntimeError, match="Home blocked"):
        finish_recording_for_home(gate, target)
    calls = []

    def stop(path, operation, timeout):
        calls.append((path, operation))
        return {"active": False}

    monkeypatch.setattr(recording, "rpc", stop)
    assert finish_recording_for_home(gate, target) == target
    assert calls == [("/fixture/socket", "stop")] and not gate.enabled


@pytest.mark.parametrize("digit", ["1", "2"])
def test_choice_before_jev(tmp_path, monkeypatch, digit):
    from dual.replay import choose_retention

    path = tmp_path / "episode"
    episode(path)
    trace = path / "logs/rtc-123/run.json"
    trace.write_text(
        json.dumps(
            dict(status="COMPLETE", completion="pedal_home", home_completed=True)
        )
    )
    replies = iter(["x", digit])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    assert choose_retention(path) is (digit == "1")
    assert choose_retention(path) is (digit == "1")
    if digit == "2":
        assert review(path, "jev", tmp_path / "accepted") is None
        assert not (tmp_path / "accepted").exists()
    for flag in (False, True):
        trace.write_text(
            json.dumps(
                dict(status="COMPLETE", completion="pedal_home", home_completed=flag)
            )
        )
        if flag:
            (path / "logs/shutdown-test.json").write_text('{"status":"PENDING"}')
        with pytest.raises(ValueError):
            choose_retention(path)


def test_idle_worker_uses_eof_and_waits_for_readback(tmp_path):
    import sys
    from deploy.fr3_sharpa_runtime.motion_worker import MotionWorker

    # Synthetic protocol peer only. A real SDK is never imported.
    child = """
import os,sys,json,time,signal
def interrupted(*args):
    os._exit(22)
signal.signal(signal.SIGINT,interrupted)
with os.fdopen(int(os.environ["SHARPA_PROTOCOL_FD"]), "w",buffering=1) as pipe:
    assert json.loads(sys.stdin.readline())["operation"]=="stream_stop"
    print(json.dumps({"status":"PASS"}),file=pipe)
    assert not sys.stdin.readline()
    time.sleep(.04)
    print(json.dumps({"operation":"shutdown","status":"PASS"}),file=pipe)
"""
    worker = MotionWorker([sys.executable, "-c", child], cwd=tmp_path, protocol_fd=True)
    worker._close_grace_s = 2
    try:
        worker.request({"operation": "stream_stop"})
    finally:
        worker.close()
    assert worker.process.returncode == 0


def test_feedback_speed_is_directional_and_handles_band_crossings():
    from dual.right_arm import limit_advance

    error = np.array([0, 0.020, 0.025, 0.030, 0.035, 0.040, 0.047])
    push = np.full(7, 0.005)
    out = limit_advance(push, error, 0.05)
    np.testing.assert_allclose(out[:2], push[:2])
    assert 0.005 > out[2] > out[3] > out[4] > 0
    np.testing.assert_allclose(out[5:], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(limit_advance(-push, -error, 0.05), -out)
    np.testing.assert_allclose(limit_advance(-push, error, 0.05), -push)
    assert 0.025 < 0.02 + limit_advance(0.023, 0.02, 0.05) < 0.04


@pytest.mark.parametrize("sign", [-1, 1])
def test_arm_limiter_no_windup_or_jump_on_reclutch(sign):
    inp, keys, leader, glove = right_inputs()
    glove.fill(0.0)
    q = np.zeros(58, dtype=np.float32)
    y = q.copy()
    keys("A")
    inp.tick(q, y, 0.0)
    q = inp.tick(q, y, 1.0)
    keys(arms="C")
    q = inp.tick(q, y, 1.01)
    keys()
    for i in range(1, 51):
        leader[2] += sign * 0.015
        leader[4] += 0.002
        y[33] = q[33]
        nxt = inp.tick(q, y, 1 + i / 30)
        assert abs(nxt[31] - y[31]) <= 0.040001
        assert abs(nxt[33] - leader[4]) < 1e-6
        np.testing.assert_array_equal(nxt[:29], np.zeros(29))
        q = nxt
    assert inp.maps["right"].limited_joints == [3]
    assert 0.039 < sign * q[31] < 0.040001
    # The arm can retreat immediately, even while the feedback is stationary.
    leader[2] -= sign * 0.008
    back = inp.tick(q, y, 3)
    assert back[31] == pytest.approx(q[31] - sign * 0.008, abs=1e-6)
    y = back.copy()
    np.testing.assert_allclose(inp.tick(back, y, 4), back, atol=1e-6)
    keys(arms="C")
    inp.tick(back, y, 5)
    leader[2] += sign * 0.7
    np.testing.assert_allclose(inp.tick(back, y, 6), back, atol=1e-6)
    assert inp.maps["right"].limited_joints == []


def test_arm_limiter_never_forces_realignment_and_preserves_hard_stop():
    inp, keys, leader, _ = right_inputs()
    q = np.zeros(58)
    y = q.copy()
    y[31] = -0.045
    keys("A")
    inp.tick(q, y, 0.0)
    q = inp.tick(q, y, 1.0)
    keys(arms="C")
    q = inp.tick(q, y, 1.01)
    keys()
    leader[2] = 0.04
    held = inp.tick(q, y, 1.1)
    assert held[31] == q[31]
    leader[2] -= 0.01
    retreat = inp.tick(held, y, 1.2)
    assert retreat[31] == pytest.approx(-0.01)
    y[31] = retreat[31] - 0.051
    with pytest.raises(RuntimeError, match="right_fr3"):
        inp.tick(retreat, y, 1.3)


def test_delayed_tick_cannot_burst_and_unlimited_axis_uses_gain():
    inp, keys, leader, _ = right_inputs()
    tracker = inp.maps["right"]
    tracker.mapper.joint_sensitivity[0] = 0.7
    zero = np.zeros(7)
    tracker.update(zero, zero, zero, 0)
    leader[0] = 0.01
    leader[1] = 0.9
    q = tracker.update(leader, zero, zero, 1.0)
    assert q[0] == pytest.approx(0.007)
    assert q[1] == pytest.approx(0.7 / 30)
    assert np.max(np.abs(tracker.update(leader, q, zero, 2.0) - zero)) < 0.04


@pytest.fixture
def recorded_round(tmp_path, monkeypatch):
    from dual import retention

    monkeypatch.setattr(retention, "LOCAL", tmp_path)
    path = tmp_path / "episodes/2026-12-24/round"
    path.parent.mkdir(parents=True)
    episode(path)
    (path / "rosbag").mkdir()
    (path / "rosbag/rosbag_0.db3").write_bytes(b"fixture")
    (path / "rosbag/metadata.yaml").write_text("metadata")
    (path / "video").mkdir()
    (path / "runtime.log").write_text("keep this log")
    monkeypatch.setattr("builtins.input", lambda _: "2")
    return path


@pytest.mark.parametrize("discard_first", [False, True])
def test_raw_cleanup_after_both_events(recorded_round, discard_first, monkeypatch):
    import os
    from dual import retention
    from dual.replay import choose_retention
    from deploy.fr3_sharpa_control.controller import DeploymentController

    path = recorded_round
    bag = path / "rosbag/rosbag_0.db3"
    # Run the real export queue with an isolated exporter that produces real MP4s.
    script = path / "deploy/fr3_sharpa_control/record_session.sh"
    script.parent.mkdir(parents=True)
    script.write_text("""set -eu
cd "$2"
ffmpeg -v error -f lavfi -i color=black:s=64x48:r=30 -frames:v 3 -c:v mpeg4 video/head.mp4
for view in left_wrist right_wrist three_cameras; do cp video/head.mp4 "video/$view.mp4"; done
echo '{"status":"COMPLETE","frames":3}' > video_export.json
""")
    ui = DeploymentController(path)
    ui.plan = {"settings": {"repository": str(path)}}
    if discard_first:
        assert not choose_retention(path)
        assert bag.exists()
    ui._queue_export(path, dict(os.environ))
    ui.wait_exports()
    assert json.loads((path / "video_export.json").read_text())["export_confirmed"]
    if not discard_first:
        assert bag.exists()
        assert not choose_retention(path)
    assert not bag.exists()
    retention.cleanup_discarded(path)
    assert (path / "raw_cleanup.log").read_text().count("原始录制已删除") == 1
    assert len(list((path / "video").glob("*.mp4"))) == 4
    assert (path / "runtime.log").read_text() == "keep this log"
    assert (path / "rosbag/metadata.yaml").read_text() == "metadata"
    assert (path / "logs/rtc-123/control.jsonl").is_file()
    assert (path / "review_choice.json").is_file()


@pytest.mark.parametrize("case", [
    "keep", "legacy", "queued", "exporting", "failed", "unconfirmed", "missing", "corrupt",
    "wrong_count", "accepted", "symlink", "split", "recording_failed", "no_probe",
])
def test_raw_cleanup_preserves_data(recorded_round, monkeypatch, case):
    import hashlib
    from dual import retention
    from dual.replay import choose_retention

    path = recorded_round
    bag = path / "rosbag/rosbag_0.db3"
    report = dict(status="COMPLETE", export_confirmed=True, frames=3)
    if case == "keep":
        monkeypatch.setattr("builtins.input", lambda _: "1")
    if case == "legacy":
        (path / "review_choice.json").write_text('{"decision":"discard"}')
    assert choose_retention(path) is (case == "keep")
    if case in ("queued", "exporting", "failed"):
        report["status"] = case.upper()
    if case == "unconfirmed":
        del report["export_confirmed"]
    if case == "accepted":
        accepted = retention.LOCAL / "accepted_lid"
        accepted.mkdir()
        key = hashlib.sha256((IDENTITY + "rtc-123").encode()).hexdigest()
        (accepted / (key + ".npz")).touch()
    if case == "symlink":
        real = path / "keep.db3"
        bag.rename(real)
        bag.symlink_to(real)
    if case == "split":
        (bag.parent / "rosbag_1.db3").touch()
    if case == "recording_failed":
        (path / "recording.json").write_text('{"status":"FAILED"}')
    (path / "video_export.json").write_text(json.dumps(report))
    if case in ("missing", "corrupt", "wrong_count", "no_probe"):
        if case != "missing":
            (path / "video/head.mp4").write_bytes(b"broken")
        if case == "wrong_count":
            monkeypatch.setattr(retention.subprocess, "run", lambda *a, **k: SimpleNamespace(
                stdout="3,2", stderr=""))
        if case == "no_probe":
            monkeypatch.setenv("PATH", "")
    else:
        monkeypatch.setattr(retention, "_check_video", lambda *args: None)
    retention.cleanup_discarded(path)
    assert bag.read_bytes() == b"fixture"

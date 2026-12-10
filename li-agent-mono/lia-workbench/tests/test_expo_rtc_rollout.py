from copy import deepcopy
from dataclasses import replace
import importlib.util
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
from inspect_robots import CameraSpec, StateField, StateSpec
from inspect_robots.types import Observation

from test_expo_rollout import setup, create, call
from lia_workbench.experiments.expo_rtc_rollout import RtcRollout
from lia_policies.pi05_single_franka.transport import packb, unpackb


@pytest.fixture
def rtc(setup):
    body, cfg, options, events = setup
    cfg.control_hz = 20.0
    body.clock = NS(now_ns=time.monotonic_ns)
    body.info = replace(
        body.info,
        observation_space=replace(
            body.info.observation_space,
            cameras=(CameraSpec("cam0", 10, 16, 3), CameraSpec("cam1", 6, 8, 3)),
            state=StateSpec((StateField("joint_pos", (7,), "rad"),)),
        ),
    )
    old_read = body.get_observation

    def read():
        raw = old_read()
        stamp = time.monotonic()
        return replace(
            raw, state_time=stamp, image_times={"cam0": stamp, "cam1": stamp}
        )

    body.get_observation = read
    options["episode_steps"] = 14

    class Judge:
        reward_events = []

        def start(self):
            self.origin = time.monotonic()

        def ready(self):
            return False

        def extend_episode(self, seconds):
            self.extended_seconds = seconds

        def finish(self):
            self.reward_events = [
                dict(event_id="lift", episode_seconds=0.15, reward=0.1)
            ]
            return "failure"

        def close(self):
            pass

    client = RtcRollout(cfg, options, mode="train", body=body, terminal_judge=Judge())
    create(client)
    yield client, events
    client.close()


def test_local_steps_continue_during_remote_inference_and_episode_has_real_actions(
    rtc, monkeypatch
):
    client, events = rtc
    server_path = Path.cwd().parent / "expo-ft/single_franka/rtc_rollout.py"
    if not server_path.is_file():
        pytest.skip("cross-repository contract test requires the sibling EXPO checkout")
    monkeypatch.syspath_prepend(str(server_path.parent.parent))
    spec = importlib.util.spec_from_file_location("server_rtc", server_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    call(client, "reset")
    calls = []

    def sample(observation):
        before = events.count("step")
        time.sleep(0.18)
        assert events.count("step") >= before + 2
        calls.append(1)
        return np.tile(observation["observation/state"] + 0.01, (50, 1))

    def operation_rpc(operation, fields):
        request = unpackb(packb(dict(operation=operation, **fields)))
        return unpackb(packb(client.handle(request)))

    rpc = NS(_call_operation=operation_rpc)
    episode = module.collect_episode(rpc, "single_franka_cap", sample)
    assert calls and len(episode["transitions"]) == 14
    assert not episode["success"]
    assert episode["reward_events"][0]["reward"] == 0.1
    assert 0 <= episode["reward_events"][0]["transition_index"] < 14
    stamps = [row["source_time"] for row in episode["transitions"]]
    assert np.median(np.diff(stamps)) == pytest.approx(0.05, abs=0.015)
    assert "stop" in events
    with pytest.raises(RuntimeError, match="consumed"):
        call(client, "reset")
    call(client, "rtc_ack", episode_id=episode["episode_id"])
    with pytest.raises(ValueError, match="per-step"):
        call(client, "step", episode_id=episode["episode_id"], action=np.zeros(7))


def test_incomplete_episode_and_wrong_identity_cannot_be_uploaded(rtc):
    client, events = rtc
    result = call(client, "reset")
    with pytest.raises(ValueError, match="identity"):
        call(
            client,
            "rtc_result",
            episode_id="old",
            request_id="old",
            actions=np.zeros((50, 7)),
        )
    with pytest.raises(RuntimeError, match="complete"):
        call(client, "rtc_episode", episode_id=result["episode_id"], offset=0)
    client.cancel.set()
    client.thread.join(2)
    assert client.status == "error" and "stop" in events


def test_mailbox_rejects_duplicate_and_shutdown_unblocks_worker():
    from lia_policies.pi05_single_franka.expo_transport import ExpoInferenceMailbox

    box = ExpoInferenceMailbox({})
    errors = []

    def work():
        try:
            box.infer({})
        except RuntimeError as error:
            errors.append(str(error))

    thread = threading.Thread(target=work)
    thread.start()
    with box.condition:
        box.condition.wait_for(lambda: box.pending is not None, timeout=1)
    with pytest.raises(ValueError, match="unexpected"):
        box.deliver("wrong", np.zeros((50, 7)))
    box.close()
    thread.join(1)
    assert errors and not thread.is_alive()


@pytest.fixture
def timed(rtc):
    from lia_policies.pi05_single_franka.protocol import JOINT_NAMES
    from lia_robots.core.embodiment import Model
    from lia_robots.core.trajectory_execution import TrajectoryStatus

    client, events = rtc
    body = client.body
    client.execution_mode = "timed_trajectory"
    body.info = replace(body.info, capabilities=frozenset({"timed_trajectory"}))
    body.model = Model(
        '<robot name="test">'
        + "".join(f'<joint name="{name}" type="revolute"/>' for name in JOINT_NAMES)
        + "</robot>",
        (),
    )
    state = NS(
        status=None,
        reject=False,
        submissions=[],
        leases=0,
        mode="policy",
        transition=None,
        switch_delay=0.08,
        switches=[],
        native_commands=[],
        native_ack=True,
        sessions=0,
        reject_switch=False,
    )

    def begin():
        assert state.mode == "policy" and state.transition is None
        state.sessions += 1
        state.status = None
        return "lease"

    body.begin_trajectory_control = begin

    def request_mode(mode):
        assert state.transition is None and mode != state.mode
        state.switches.append(mode)
        state.transition = mode, time.monotonic() + state.switch_delay

    def mode_ready():
        mode, deadline = state.transition
        if time.monotonic() < deadline:
            return False
        if state.reject_switch:
            raise RuntimeError("controller handoff was rejected")
        state.mode = mode
        state.status = None
        state.transition = None
        return True

    def native_target(target, *, hold=False):
        assert state.mode == "gello" and state.transition is None
        state.native_commands.append((target.copy(), hold))
        body.q = target.copy()

    body.request_control_mode = request_mode
    body.control_mode_ready = mode_ready
    body.submit_joint_target = native_target
    body.joint_target_applied = lambda: state.native_ack

    def renew(session):
        assert session == "lease"
        state.leases += 1

    def submit(session, trajectory, *, start_delay_s, start_at_s=None):
        assert session == "lease"
        assert state.mode == "policy" and state.transition is None
        state.submissions.append((trajectory, start_delay_s))
        state.status = TrajectoryStatus(
            str(len(state.submissions)), "submitted", time.monotonic()
        )
        return state.status

    body.submit_trajectory = submit
    body.renew_control_lease = renew
    body.trajectory_status = (
        lambda _: None
        if state.status is None
        else replace(state.status, phase="rejected" if state.reject else "accepted")
    )
    return client, events, state


def drive(client, *, delay=0.18):
    call(client, "reset")
    answered = set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = call(client, "rtc_poll")
        if state["state"] in ("done", "error", "discarded"):
            return state
        pending = state["inference"]
        if pending and pending["request_id"] not in answered:
            time.sleep(delay)
            q = pending["observation"]["observation/state"]
            call(
                client,
                "rtc_result",
                episode_id=state["episode_id"],
                request_id=pending["request_id"],
                actions=np.tile(q + 0.01, (50, 1)),
            )
            answered.add(pending["request_id"])
        else:
            time.sleep(0.005)
    raise AssertionError("local episode did not finish")


def test_original_rtc_protocol_transports_accepted_reference_and_guidance(timed):
    client, events, state = timed
    client.created = False
    handshake = client.handle(
        dict(
            operation="create_env",
            contract=deepcopy(client.contract),
            example_action=np.zeros((1, 7)),
            deferred_reward_protocol=1,
            rtc_guidance_protocol=1,
            rtc_inference_budget_s=0.1,
        )
    )
    assert handshake["rtc_guidance_protocol"] == 1
    client.options["episode_steps"] = 30
    client.options["policy"].update(execute_steps=8, refill_ratio=0.8, lead_time_s=0.05)
    contexts = []
    call(client, "reset")
    answered = set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = unpackb(packb(call(client, "rtc_poll")))
        if response["state"] != "running":
            break
        pending = response["inference"]
        if pending is None or pending["request_id"] in answered:
            time.sleep(0.005)
            continue
        context = pending["rtc_context"]
        contexts.append(context)
        time.sleep(0.06)
        info = dict(
            protocol=1,
            algorithm="original_rtc_vjp_soft_mask",
            guided=context["has_previous"],
        )
        if context["has_previous"]:
            info.update(
                {
                    key: context[key]
                    for key in ("delay_steps", "overlap_steps", "source_inference_id")
                }
            )
            actions = context["reference_actions"].copy()
        else:
            actions = np.tile(
                pending["observation"]["observation/state"] + 0.01, (50, 1)
            )
        call(
            client,
            "rtc_result",
            episode_id=response["episode_id"],
            request_id=pending["request_id"],
            actions=actions,
            rtc_guidance=info,
        )
        answered.add(pending["request_id"])
    assert response["state"] == "done", response
    assert not contexts[0]["has_previous"]
    assert any(ctx["has_previous"] for ctx in contexts)
    assert len(state.submissions) >= 2
    assert not any(
        isinstance(e, dict) and e.get("status") == "rtc_reference_stale_rejected"
        for e in events
    )
    assert len(contexts) <= len(state.submissions) + 1
    assert all(
        0 < ctx["delay_steps"] <= ctx["overlap_steps"] <= 50
        for ctx in contexts
        if ctx["has_previous"]
    )


@pytest.fixture
def scheduled_rtc(timed, monkeypatch):
    from lia_workbench.experiments import expo_rtc_rollout as module
    from lia_policies.pi05_single_franka.expo_transport import ExpoInferenceMailbox
    from lia_policies.pi05_single_franka.protocol import SingleFrankaConfig
    from lia_robots.core.trajectory_execution import TrajectoryStatus

    client, events, state = timed
    clock = NS(now=100.0)
    monkeypatch.setattr(module, "time", NS(monotonic=lambda: clock.now))
    body = client.body
    raw = body.get_observation()
    body.clock = NS(now_ns=lambda: int((clock.now + 1000) * 1e9))
    body.get_observation = lambda: replace(
        raw,
        state_time=clock.now + 1000,
        image_times=dict(cam0=clock.now + 1000, cam1=clock.now + 1000),
    )

    def submit(session, trajectory, *, start_delay_s, start_at_s):
        state.submissions.append((trajectory, start_delay_s))
        state.status = TrajectoryStatus(
            str(len(state.submissions)), "submitted", clock.now
        )
        return state.status

    body.submit_trajectory = submit
    body.trajectory_status = lambda _: (
        replace(
            state.status,
            phase="accepted",
            accepted_at_s=state.status.submitted_at_s + 0.01,
        )
        if state.status is not None and clock.now >= state.status.submitted_at_s + 0.01
        else state.status
    )

    class Policy:
        settings = SingleFrankaConfig(
            "test://5999", execute_steps=8, refill_ratio=0.8, lead_time_s=0.05
        )

        def __init__(self):
            self.client = ExpoInferenceMailbox(
                dict(rtc_guidance_protocol=1, rtc_inference_budget_s=0.218)
            )
            self.pending = None
            self.requests = []
            self.latency = 0.218
            self.invalidations = 0

        def submit_observation(self, observation):
            assert self.pending is None, "a reply was overwritten before adoption"
            receipt = dict(
                inference_id=str(len(self.requests)),
                source_state_time_s=observation.state_time,
                source_image_times_s=observation.image_times,
            )
            context = self.client.context_provider(
                receipt, self.client.inference_budget_s
            )
            self.requests.append((clock.now, context))
            self.pending = receipt, context, clock.now, self.latency
            return True

        def take_ready(self):
            if self.pending is None:
                return None
            receipt, context, sampled, latency = self.pending
            if clock.now < sampled + latency:
                return None
            self.pending = None
            self.client.durations.append(latency)
            receipt["rtc_guidance"] = dict(
                guided=context["has_previous"],
                **{
                    key: context[key]
                    for key in ("delay_steps", "source_inference_id")
                    if key in context
                },
            )
            return np.tile(raw.state["joint_pos"], (50, 1)), receipt, sampled

        def invalidate(self):
            self.pending = None
            self.invalidations += 1

    policy = Policy()
    execution = module._TimedExecution(body, policy, events.append, lambda: False)

    def tick(now):
        clock.now = now
        execution.poll()
        return execution.action(body.get_observation())

    return NS(
        tick=tick,
        clock=clock,
        execution=execution,
        policy=policy,
        state=state,
        events=events,
    )


def test_rtc_schedules_one_fresh_inference_per_accepted_reference(scheduled_rtc):
    run = scheduled_rtc
    for tick in range(201):
        run.tick(100 + tick / 20)
    requests = run.policy.requests
    assert len(requests) >= 24
    assert len(requests) <= len(run.state.submissions) + 1
    assert not requests[0][1]["has_previous"]
    assert all(context["has_previous"] for _, context in requests[1:])
    assert [context["source_inference_id"] for _, context in requests[1:]] == [
        str(i) for i in range(len(requests) - 1)
    ]
    starts = [
        e["trajectory_start_at_monotonic_s"]
        for e in run.events
        if isinstance(e, dict) and e.get("event") == "trajectory_submitted"
    ]
    np.testing.assert_allclose(np.diff(starts), 0.35, atol=1e-10)
    assert not any(
        isinstance(e, dict) and e.get("status", "").endswith("rejected")
        for e in run.events
    )
    assert requests[1][0] > starts[0] + 0.05


def test_rtc_overrun_still_rejects_expired_prefix_and_requests_fresh_input(
    scheduled_rtc,
):
    run = scheduled_rtc
    for tick in range(7):
        run.tick(100 + tick / 20)
    run.policy.latency = 0.8
    for tick in range(7, 23):
        run.tick(100 + tick / 20)
    run.policy.latency = 0.218
    run.tick(101.15)
    rejected = [
        e
        for e in run.events
        if isinstance(e, dict) and e.get("status") == "rtc_reference_stale_rejected"
    ]
    assert len(rejected) == 1
    assert rejected[0]["reference_inference_id"] == rejected[0]["active_inference_id"]
    assert rejected[0]["required_prefix_s"] > rejected[0]["guided_prefix_s"]
    assert run.policy.requests[-1][0] == 101.15
    assert run.policy.requests[-1][1]["source_inference_id"] == "0"


def test_fixed_prefix_still_rejects_actual_overrun_before_submission(scheduled_rtc):
    run = scheduled_rtc
    cfg = NS(
        **{
            **vars(run.policy.settings),
            "control_hz": 30,
            "envelope": run.policy.settings.envelope,
            "joint_names": run.policy.settings.joint_names,
        }
    )
    run.policy.settings = cfg
    run.execution.scheduler.config = cfg
    run.execution.rtc_reference.config = cfg
    run.execution.rtc_reference.prefix_steps = 10
    run.policy.latency = 0.18
    for tick in range(22):
        run.tick(100 + tick / 30)
    assert len(run.state.submissions) >= 2
    assert all(ctx.get("delay_steps") == 10 for _, ctx in run.policy.requests[1:])
    run.policy.latency = 0.4
    for tick in range(22, 45):
        before = len(run.state.submissions)
        run.tick(100 + tick / 30)
        rejected = [
            e
            for e in run.events
            if isinstance(e, dict) and e.get("status") == "rtc_reference_stale_rejected"
        ]
        if rejected:
            assert len(run.state.submissions) == before
            assert rejected[-1]["required_prefix_s"] > 10 / 30
            assert rejected[-1]["guided_prefix_s"] == 10 / 30
            break
    else:
        pytest.fail("actual prefix overrun was not rejected")
    accepted_id = run.execution.scheduler.active.metadata["inference_id"]
    run.policy.latency = 0.18
    for next_tick in range(tick + 1, tick + 46):
        run.tick(100 + next_tick / 30)
        if len(run.state.submissions) > before:
            assert (
                run.execution.pending_reference[1]["rtc_guidance"][
                    "source_inference_id"
                ]
                == accepted_id
            )
            run.tick(100 + (next_tick + 1) / 30)
            assert (
                run.execution.scheduler.active.metadata["inference_id"] != accepted_id
            )
            break
    else:
        pytest.fail("fresh inference did not resume after a late block was rejected")


def test_rtc_resume_clears_outstanding_request_and_reference(scheduled_rtc):
    run = scheduled_rtc
    for tick in range(8):
        run.tick(100 + tick / 20)
    assert run.execution.rtc_request_pending
    assert run.policy.requests[-1][1]["has_previous"]
    run.execution.resume_policy()
    assert not run.execution.rtc_request_pending
    run.tick(100.4)
    assert run.policy.invalidations == 1
    assert not run.policy.requests[-1][1]["has_previous"]


def test_home_between_rtc_episodes_waits_for_worker_and_explicit_start(
    timed, monkeypatch
):
    from contextlib import contextmanager
    from lia_workbench.experiments import pi05_single_franka
    from lia_workbench.experiments.expo_rollout import _prepare_episode

    client, events, state = timed
    assert drive(client)["state"] == "done"
    old_id, old_rows = client.episode_id, list(client.rows)
    call(client, "rtc_ack", episode_id=old_id)
    homes, prompts = [], []

    @contextmanager
    def home(body, cfg, config):
        assert body is client.body
        assert not client.thread.is_alive()
        assert client.episode_id == old_id
        assert client.rows == old_rows
        homes.append(config)
        yield iter([{"event": "home_result", "reached": True}])

    def reply(prompt):
        prompts.append(prompt)
        assert client.episode_id == old_id
        assert not client.thread.is_alive()
        if len(prompts) == 1:
            return "h"
        assert len(homes) == 1
        return ""

    monkeypatch.setattr(pi05_single_franka, "_home_episode", home)
    monkeypatch.setattr("builtins.input", reply)
    client._prepare = lambda: _prepare_episode(
        client.body, client.cfg, client.options, "jev", events.append
    )
    call(client, "reset")
    assert client.episode_id != old_id and len(prompts) == 2
    client.cancel.set()
    client.thread.join(2)


def test_unknown_reward_is_discarded_then_requires_ack_and_manual_reset(timed, capsys):
    from lia_workbench.experiments.expo_jev_reward import UnknownRewardOutcome

    client, events, state = timed
    preparations = []
    client._prepare = lambda: preparations.append("manual")

    def unknown():
        raise UnknownRewardOutcome("uncertain Jev decision")

    client.terminal_judge.finish = unknown
    result = drive(client, delay=0.01)
    assert result["state"] == "discarded" and result["error"] is None
    assert "stop" in events and not client.rows
    assert preparations == ["manual"]
    assert "本回合已丢弃" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="complete"):
        call(client, "rtc_episode", episode_id=client.episode_id, offset=0)
    with pytest.raises(RuntimeError, match="consumed"):
        call(client, "reset")
    with pytest.raises(RuntimeError, match="incomplete"):
        call(client, "rtc_ack", episode_id=client.episode_id)

    server_path = Path.cwd().parent / "expo-ft/single_franka/rtc_rollout.py"
    spec = importlib.util.spec_from_file_location("server_unknown_rtc", server_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    operations = []

    def rpc(operation, fields):
        operations.append(operation)
        return client.handle(dict(operation=operation, **fields))

    episode = module.collect_episode(
        NS(_call_operation=rpc),
        "single_franka_cap",
        lambda _: pytest.fail("discarded episode must not infer"),
    )
    assert episode["discarded"] and "transitions" not in episode
    assert operations == ["rtc_poll"]
    call(client, "rtc_discard_ack", episode_id=client.episode_id)
    with pytest.raises(RuntimeError, match="incomplete"):
        call(client, "rtc_discard_ack", episode_id=client.episode_id)
    old_id = client.episode_id
    call(client, "reset")
    assert client.episode_id != old_id and preparations == ["manual", "manual"]
    client.cancel.set()
    client.thread.join(2)


def test_unknown_reward_does_not_hide_stop_failure(timed):
    from lia_workbench.experiments.expo_jev_reward import UnknownRewardOutcome

    client, events, state = timed

    def unknown():
        client.body.fail_stop = True
        raise UnknownRewardOutcome("uncertain Jev decision")

    client.terminal_judge.finish = unknown
    try:
        result = drive(client, delay=0.01)
        assert result["state"] == "error" and "unconfirmed" in result["error"]
        with pytest.raises(RuntimeError, match="incomplete"):
            call(client, "rtc_discard_ack", episode_id=client.episode_id)
    finally:
        client.body.fail_stop = False


def test_timed_interface_submits_chunks_renews_and_records_references(timed):
    client, events, state = timed
    client.options["episode_steps"] = 40
    client.options["policy"]["refill_ratio"] = 0.1
    result = drive(client)
    assert result["state"] == "done", result
    assert len(state.submissions) >= 2
    assert state.leases >= 40 and "step" not in events
    assert len(client.rows) == 40
    active = [r for r in client.rows if r["action_metadata"]["submission_id"]]
    assert active
    assert any(
        not np.allclose(r["actions"], r["observations"]["observation/state"])
        for r in active
    )
    assert client.rows[-1]["dones"] and not client.result["success"]
    assert client.result["reward_events"][0]["reward"] == 0.1
    assert "stop" in events
    for trajectory, lead in state.submissions:
        assert lead == 0.0 and np.all(np.diff(trajectory.times) > 0)


def test_projected_actions_reach_server_replay_across_two_episodes(timed, monkeypatch):
    client, events, state = timed
    server_path = Path.cwd().parent / "expo-ft/single_franka/rtc_rollout.py"
    if not server_path.is_file():
        pytest.skip("cross-repository contract test requires the sibling EXPO checkout")
    monkeypatch.syspath_prepend(str(server_path.parent.parent))
    spec = importlib.util.spec_from_file_location("server_projected_rtc", server_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client.options["episode_steps"] = 20

    def sample(observation):
        actions = np.tile(observation["observation/state"], (50, 1))
        actions[:, 1] += np.resize([0.0, 0.0, 0.06, 0.06], 50)
        return actions

    def rpc(operation, fields):
        return unpackb(
            packb(client.handle(unpackb(packb(dict(operation=operation, **fields)))))
        )

    for _ in range(2):
        call(client, "reset")
        episode = module.collect_episode(
            NS(_call_operation=rpc), "single_franka_cap", sample
        )
        rows = episode["transitions"]
        assert len(rows) == 20
        projected = [r for r in rows if r["action_metadata"].get("velocity_projected")]
        assert projected
        for row in projected:
            meta = row["action_metadata"]
            trajectory, lead = state.submissions[int(meta["submission_id"]) - 1]
            elapsed = (
                meta["reference_at_monotonic_s"]
                - meta["trajectory_start_at_monotonic_s"]
            )
            expected = trajectory.sample(elapsed - lead)[0]
            np.testing.assert_allclose(row["actions"], expected)
            assert not row["is_hil"]
            assert meta["max_velocity_correction_rad"] <= 0.05
        call(client, "rtc_ack", episode_id=episode["episode_id"])
    for trajectory, _ in state.submissions:
        np.testing.assert_allclose(np.diff(trajectory.times[1:]), 0.05)
        assert np.max(abs(np.diff(trajectory.positions, axis=0)) / 0.05) <= 0.5 + 1e-9


def test_rtc_records_real_run_with_one_writer_and_flushes_inference_events(
    timed, tmp_path
):
    import lia_workbench as wb

    client, events, state = timed
    run = wb.init(project="rtc-recording-test", dir=tmp_path, review=False)
    writers = []

    def log(record):
        writers.append((record["event"], threading.get_ident()))
        run.log(record)

    client.log = log
    try:
        result = drive(client, delay=0.05)
        assert result["state"] == "done", result
        client.close()
        assert client.inference_events.empty()
    finally:
        client.close()
        client.log = lambda _: None
        run.finish()
    records = list(wb.read_records(run.path))
    inference = [r.data for r in records if r.data["event"] == "pi05_inference"]
    assert any(r["status"] == "succeeded" for r in inference)
    started = {r["inference_id"] for r in inference if r["status"] == "started"}
    ended = {
        r["inference_id"] for r in inference if r["status"] in ("succeeded", "failed")
    }
    assert started == ended
    assert {writer for event, writer in writers if event == "pi05_inference"} == {
        client.thread.ident
    }
    assert any(r.data["event"] == "expo_trajectory_sample" for r in records)
    assert any(r.data["event"] == "stop" and r.data["confirmed"] for r in records)


def test_inference_recording_failure_stops_and_excludes_episode(timed):
    client, events, state = timed

    def log(record):
        if record["event"] == "pi05_inference":
            raise RuntimeError("recording sink failed")

    client.log = log
    result = drive(client, delay=0.01)
    assert result["state"] == "error" and "recording sink failed" in result["error"]
    assert "stop" in events
    with pytest.raises(RuntimeError, match="complete"):
        call(client, "rtc_episode", episode_id=client.episode_id, offset=0)


def test_inference_recording_overflow_is_latched_and_prevents_motion(timed):
    client, events, state = timed
    for index in range(client.inference_events.maxsize):
        client._record_inference({"event": "pi05_inference", "index": index})
    with pytest.raises(RuntimeError, match="buffer exhausted"):
        client._record_inference({"event": "pi05_inference"})
    result = drive(client)
    assert result["state"] == "error" and "buffer exhausted" in result["error"]
    assert "stop" in events and not state.submissions


def test_timed_rejection_aborts_entire_episode(timed):
    client, events, state = timed
    state.reject = True
    result = drive(client)
    assert result["state"] == "error" and "rejected" in result["error"]
    with pytest.raises(RuntimeError, match="complete"):
        call(client, "rtc_episode", episode_id=client.episode_id, offset=0)
    assert "stop" in events and "step" not in events


def test_timed_train_rejects_slowed_timebase_before_reset(rtc):
    client, events = rtc
    options = deepcopy(client.options)
    options.update(execution_mode="timed_trajectory")
    options["policy"]["speed_scale"] = 0.25
    with pytest.raises(ValueError, match="20 Hz replay"):
        RtcRollout(
            client.cfg,
            options,
            mode="train",
            body=client.body,
            terminal_judge=client.terminal_judge,
        )
    assert "reset" not in events


def test_timed_unconfirmed_goal_cannot_silently_enter_replay(timed):
    client, events, state = timed
    client.body.trajectory_status = lambda _: state.status
    result = drive(client)
    assert result["state"] == "error" and "acceptance timed out" in result["error"]
    assert "stop" in events
    with pytest.raises(RuntimeError, match="complete"):
        call(client, "rtc_episode", episode_id=client.episode_id, offset=0)


def test_timed_cancel_before_dispatch_sends_no_trajectory(timed):
    client, events, state = timed

    def log(record):
        if record.get("event") == "trajectory_submission_started":
            client.cancel.set()

    client.log = log
    result = drive(client)
    assert result["state"] == "error" and "cancelled" in result["error"]
    assert not state.submissions and "stop" in events


@pytest.mark.parametrize("label", ["success", "failure", "cup_toppled", "discard"])
def test_review_holds_stopped_episode_until_operator_decides(timed, tmp_path, label):
    from test_expo_jev_reward import review_judge

    client, events, state = timed
    entered, answered = threading.Event(), threading.Event()

    def review(_):
        assert "stop" in events
        entered.set()
        while not answered.wait(0.01):
            if client.cancel.is_set():
                raise RuntimeError("review cancelled")
        return label

    judge, logs = review_judge(tmp_path, review)
    judge.start = lambda: setattr(judge, "origin", time.monotonic())
    judge.ready = lambda: False
    client.terminal_judge = judge
    results = []
    driver = threading.Thread(target=lambda: results.append(drive(client)), daemon=True)
    driver.start()
    try:
        assert entered.wait(3)
        count = len(state.submissions)
        assert client.rows and client.status == "running"
        time.sleep(0.15)
        assert len(state.submissions) == count
        with pytest.raises(RuntimeError, match="complete"):
            call(client, "rtc_episode", episode_id=client.episode_id, offset=0)
        with pytest.raises(RuntimeError, match="consumed"):
            call(client, "reset")
        answered.set()
        driver.join(3)
        assert not driver.is_alive()
        assert results[0]["state"] == ("discarded" if label == "discard" else "done")
        if label == "discard":
            assert client.rows == []
            call(client, "rtc_discard_ack", episode_id=client.episode_id)
        else:
            server_path = Path.cwd().parent / "expo-ft/single_franka/rtc_rollout.py"
            spec = importlib.util.spec_from_file_location(
                "review_server_rtc", server_path
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            def rpc(operation, fields):
                return unpackb(
                    packb(
                        client.handle(
                            unpackb(packb(dict(operation=operation, **fields)))
                        )
                    )
                )

            episode = module.collect_episode(
                NS(_call_operation=rpc),
                "single_franka_cap",
                lambda _: pytest.fail("completed episode must not infer"),
                task_reward={
                    "version": "cap_jev_v3",
                    "minimum_probability": 0.8,
                    "terminal_rewards": {
                        "success": 1.0,
                        "failure": -0.5,
                        "cup_toppled": -1.0,
                    },
                },
            )
            assert episode["success"] == (label == "success")
            assert (
                episode["transitions"][-1]["rewards"]
                == {"success": 1.0, "failure": -0.5, "cup_toppled": -1.0}[label]
            )
            assert sum(e["reward"] for e in episode["reward_events"]) == pytest.approx(
                -0.1
            )
            assert all(
                r["action_metadata"]["reward_provenance"]["source"] == "human_review"
                for r in episode["transitions"]
            )
            assert not any(r["is_hil"] for r in episode["transitions"])
            call(client, "rtc_ack", episode_id=client.episode_id)
    finally:
        answered.set()
        driver.join(3)


class OperatorInput:
    identity = {"gello_serial": "fake"}
    config = NS(
        left=NS(
            joint_sensitivity=(0.7, 0.7, 1, 1, 1, 1, 1),
            max_relative_delta=(1.5,) * 7,
            joint_limit_margin=(0.01,) * 7,
        ),
        max_target_velocity=0.8,
    )

    def __init__(self, fail_at=None):
        self.count = 0
        self.fail_at = fail_at

    def reset(self):
        self.count = 0

    def poll(self):
        self.count += 1
        if self.count == self.fail_at:
            raise RuntimeError("GELLO feedback stale")
        events = {
            3: [("takeover", "pressed")],
            4: [("takeover", "released")],
            13: [("takeover", "pressed")],
            14: [("takeover", "released")],
            18: [("resume", "pressed")],
            25: [("finish", "pressed")],
        }.get(self.count, [])
        down = {"takeover"} if self.count in (3, 13) else set()
        return np.full(7, self.count * 0.005), time.monotonic(), events, down


@pytest.mark.parametrize("choice", ["keep", "discard", "discard_home"])
def test_assisted_retention_before_scoring_and_replay(timed, monkeypatch, choice):
    from lia_workbench.experiments import expo_rollout

    client, events, state = timed
    client.operator_input = OperatorInput()
    client.options.update(episode_steps=14, assisted_episode_steps=80)
    reviewed = []
    client.terminal_judge.freeze = lambda: reviewed.append("freeze")
    finish = client.terminal_judge.finish

    def score():
        reviewed.append("score")
        return finish()

    def review():
        assert events[-1] != "step" and "stop" in events
        assert reviewed == ["freeze"]
        assert client.rows and client.status == "running"
        with pytest.raises(RuntimeError, match="complete"):
            call(client, "rtc_episode", episode_id=client.episode_id, offset=0)
        return choice

    client.terminal_judge.finish = score
    client.review_assisted = review
    outcome = drive(client, delay=0.02)
    assert outcome["state"] == ("done" if choice == "keep" else "discarded"), outcome
    if choice == "keep":
        assert reviewed == ["freeze", "score"]
        assert all(
            r["action_metadata"]["episode_retention"]["choice"] == "keep"
            for r in client.rows
        )
        assert not client.take_discard_home_request()
    else:
        assert reviewed == ["freeze"]
        assert client.rows == [] and client.result is None
        with pytest.raises(RuntimeError, match="complete"):
            call(client, "rtc_episode", episode_id=client.episode_id, offset=0)
        with pytest.raises(RuntimeError, match="consumed"):
            call(client, "reset")
        call(client, "rtc_discard_ack", episode_id=client.episode_id)
        homes = []

        def home(*args):
            assert not client.thread.is_alive()
            assert client.rows == []
            homes.append(True)

        monkeypatch.setattr(expo_rollout, "_return_home", home)
        monkeypatch.setattr("builtins.input", lambda _: "")
        client._prepare = lambda: expo_rollout._prepare_episode(
            client.body,
            client.cfg,
            client.options,
            "jev",
            events.append,
            home_requested=client.take_discard_home_request(),
        )
        call(client, "reset")
        assert homes == ([True] if choice == "discard_home" else [])
        assert not client.take_discard_home_request()
        assert client.retention is None and not client.human_assisted
        client.cancel.set()
        client.thread.join(2)


def test_autonomous_episode_does_not_ask_retention(timed):
    client, _, _ = timed
    client.review_assisted = lambda: pytest.fail("autonomous episode must not prompt")
    assert drive(client)["state"] == "done"


def test_retention_cleanup_fault_prevents_home_and_replay(timed):
    client, events, _ = timed
    client.operator_input = OperatorInput()
    client.options.update(episode_steps=14, assisted_episode_steps=80)
    client.terminal_judge.freeze = lambda: None

    def review():
        client.body.fail_stop = True
        return "discard_home"

    client.review_assisted = review
    try:
        assert drive(client, delay=0.02)["state"] == "error"
        assert not client.take_discard_home_request()
    finally:
        client.body.fail_stop = False


def test_gello_a_toggle_resume_and_finish_keep_real_20hz_rows(timed):
    client, events, state = timed
    client.operator_input = OperatorInput()
    client.options["episode_steps"] = 14
    client.options["assisted_episode_steps"] = 80
    outcome = drive(client, delay=0.02)
    assert outcome["state"] == "done", outcome
    rows = client.rows
    sources = [row["action_metadata"]["control_source"] for row in rows]
    assert "human" in sources and "hold" in sources and "ending" in sources
    assert sources.index("human") < sources.index("hold")
    assert "policy" in sources[sources.index("hold") :]
    assert len(rows) == 32
    assert client.terminal_judge.extended_seconds == 4
    assert client.result["human_assisted"]
    assert all(
        row["is_hil"] == (source == "human") for row, source in zip(rows, sources)
    )
    assert np.median(np.diff([row["source_time"] for row in rows])) == pytest.approx(
        0.05, abs=0.01
    )
    assert state.native_commands and state.sessions == 2
    assert state.switches == ["gello", "policy", "gello"]
    for row in rows:
        if row["is_hil"]:
            assert row["action_metadata"]["execution_mode"] == "gello_impedance"
            assert row["action_metadata"]["action_source"] == "submitted_joint_target"
            assert any(
                np.allclose(row["actions"], target)
                for target, _ in state.native_commands
            )
    assert all(
        np.allclose(t.positions[0], t.positions[-1])
        for t, _ in state.submissions
        if len(t.times) == 2
    )
    assert np.max(np.diff([row["source_time"] for row in rows])) < 0.09
    allowed = {"policy", "human", "acquiring", "hold", "ending"}
    assert set(sources) <= allowed
    first_human = sources.index("human")
    first_hold = sources.index("hold")
    before = {r["action_metadata"].get("inference_id") for r in rows[:first_human]} - {
        None
    }
    after = {
        r["action_metadata"].get("inference_id")
        for r in rows[first_hold:]
        if r["action_metadata"]["control_source"] == "policy"
    } - {None}
    assert before and after and before.isdisjoint(after)
    server_path = Path.cwd().parent / "expo-ft/single_franka/rtc_rollout.py"
    if server_path.is_file():
        spec = importlib.util.spec_from_file_location(
            "server_handoff_validation", server_path
        )
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
        server.validate_episode(rows, client.result["success"])
    assert not any(row["dones"] for row in rows[:-1]) and rows[-1]["dones"]


@pytest.mark.parametrize("failure", ["rejected", "timeout", "unconfirmed_target"])
def test_native_handoff_failure_stops_and_prevents_training_upload(timed, failure):
    client, events, state = timed
    client.operator_input = OperatorInput()
    client.options.update(episode_steps=80, assisted_episode_steps=80)
    if failure == "rejected":
        state.reject_switch = True
    elif failure == "timeout":
        state.switch_delay = 2.0
    else:
        state.native_ack = False
    result = drive(client, delay=0.02)
    assert result["state"] == "error", result
    assert "stop" in events
    assert "handoff" in result["error"] or "acknowledged" in result["error"]
    with pytest.raises(RuntimeError, match="complete"):
        call(client, "rtc_episode", episode_id=client.episode_id, offset=0)


def test_a_during_policy_resume_returns_to_native_without_new_policy_actions(timed):
    client, events, state = timed

    class ReTakeover(OperatorInput):
        def poll(self):
            q, stamp, edges, down = super().poll()
            if self.count == 19:
                edges, down = [("takeover", "pressed")], {"takeover"}
            if self.count == 20:
                edges, down = [("takeover", "released")], set()
            if self.count == 25:
                edges = []
            if self.count == 36:
                edges = [("finish", "pressed")]
            return q, stamp, edges, down

    client.operator_input = ReTakeover()
    client.options.update(episode_steps=80, assisted_episode_steps=80)
    result = drive(client, delay=0.02)
    assert result["state"] == "done", result
    sources = [r["action_metadata"]["control_source"] for r in client.rows]
    assert "policy" not in sources[sources.index("human") + 1 :]
    assert state.switches == ["gello", "policy", "gello"]


def test_assisted_limit_persists_after_resume_and_resets_for_next_episode(timed):
    client, events, state = timed

    class NoFinish(OperatorInput):
        def poll(self):
            q, stamp, events, down = super().poll()
            return q, stamp, [e for e in events if e[0] != "finish"], down

    client.operator_input = NoFinish()
    client.options.update(episode_steps=14, assisted_episode_steps=40)
    assert drive(client, delay=0.02)["state"] == "done"
    assert len(client.rows) == 40
    assert client.rows[-1]["action_metadata"]["control_source"] == "policy"
    assert client.result["human_assisted"]
    call(client, "rtc_ack", episode_id=client.episode_id)
    client.operator_input = None
    assert drive(client, delay=0.02)["state"] == "done"
    assert len(client.rows) == 14
    assert not client.result["human_assisted"]


def test_gello_feedback_loss_aborts_instead_of_resuming_policy(timed):
    client, events, state = timed
    client.operator_input = OperatorInput(fail_at=7)
    outcome = drive(client, delay=0.02)
    assert outcome["state"] == "error" and "stale" in outcome["error"]
    assert "stop" in events
    with pytest.raises(RuntimeError, match="complete"):
        call(client, "rtc_episode", episode_id=client.episode_id, offset=0)


@pytest.mark.parametrize(
    "autonomous_steps,takeover_step,expected",
    [(400, None, 400), (400, 399, 1200), (1200, None, 1200), (1200, 1199, 1200)],
)
def test_real_step_and_judge_limits_agree_at_twenty_and_sixty_seconds(
    rtc, tmp_path, monkeypatch, autonomous_steps, takeover_step, expected
):
    from lia_workbench.experiments.expo_jev_reward import JevEpisodeReward

    client, events = rtc
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    client.body.clock = NS(now_ns=lambda: round(clock[0] * 1e9) + 1)
    client.options.update(episode_steps=autonomous_steps, assisted_episode_steps=1200)
    seconds = autonomous_steps / 20
    judge = JevEpisodeReward(
        None,
        NS(settings={"episode_seconds": seconds}),
        directory=tmp_path,
        log=lambda _: None,
    )
    finished = []

    def start():
        judge.started, judge.origin, judge.episode_seconds, judge.error = (
            clock[0],
            clock[0],
            seconds,
            None,
        )
        judge.reward_events = []

    def finish():
        finished.append(clock[0])
        return "failure"

    judge.start, judge.finish = start, finish
    client.terminal_judge = judge
    client._base("reset")
    for step in range(1, expected + 1):
        client._base("step", action=client.body.q.copy())
        clock[0] = 100 + step / 20
        if step == takeover_step:
            intervention = NS(assisted=True, observe=lambda _: None)
            client._observe_operator(intervention, None)
        response = client._base("get_observation")
        assert response["done"] == (step == expected)
    assert finished == [100 + expected / 20]
    assert client.steps == expected


def test_expired_prepared_goal_is_not_dispatched(timed, monkeypatch):
    from lia_workbench.experiments import expo_rtc_rollout as module
    from lia_policies.pi05_single_franka.protocol import SingleFrankaConfig

    client, events, state = timed
    clock = NS(now=100.0)
    monkeypatch.setattr(module, "time", NS(monotonic=lambda: clock.now))
    q = client.body.get_observation().state["joint_pos"]
    ready = (
        np.tile(q, (50, 1)),
        dict(
            inference_id="late",
            source_state_time_s=99.9,
            source_image_times_s={"cam0": 99.9},
        ),
        99.9,
    )
    policy = NS(
        settings=SingleFrankaConfig("test://5999", lead_time_s=0.05),
        submit_observation=lambda obs: None,
        take_ready=lambda: ready,
    )

    def log(record):
        events.append(record)
        if record.get("event") == "trajectory_submission_started":
            clock.now += 0.06

    execution = module._TimedExecution(client.body, policy, log, lambda: False)
    execution.action(client.body.get_observation())
    assert not state.submissions
    assert execution.pending is None and execution.scheduler.active is None
    assert any(
        isinstance(e, dict) and e.get("status") == "submission_window_rejected"
        for e in events
    )


def test_replay_uses_fixed_origin_and_keeps_actual_submission_time(timed):
    from lia_workbench.experiments.expo_rtc_rollout import _TimedExecution
    from lia_policies.pi05_single_franka.protocol import SingleFrankaConfig
    from lia_policies.pi05_single_franka.rtc import TimedPlan
    from lia_robots.core.trajectory_execution import TrajectoryStatus

    client, _, _ = timed
    policy = NS(settings=SingleFrankaConfig("test://5999"))
    execution = _TimedExecution(client.body, policy, lambda record: None, lambda: False)
    q = client.body.get_observation().state["joint_pos"]
    plan = TimedPlan(
        np.array([0.0, 0.1]), np.array([q, q + 0.01]), 0.0, {}, np.zeros((2, 7)), 100.0
    )
    execution.pending = plan, TrajectoryStatus("fixed", "submitted", 100.009)
    action, metadata = execution.reference(now=100.03)
    np.testing.assert_allclose(action, plan.reference(0.08), atol=1e-12)
    assert metadata["submitted_at_monotonic_s"] == 100.009
    assert metadata["trajectory_start_at_monotonic_s"] == 100.0


def test_current_session_cancelled_trajectory_still_aborts_rollout(timed):
    from lia_workbench.experiments.expo_rtc_rollout import _TimedExecution
    from lia_policies.pi05_single_franka.protocol import SingleFrankaConfig
    from lia_robots.core.trajectory_execution import TrajectoryStatus

    client, events, _ = timed
    policy = NS(settings=SingleFrankaConfig("test://5999"))
    execution = _TimedExecution(client.body, policy, events.append, lambda: False)
    execution.active_id = "current"
    client.body.trajectory_status = lambda session: TrajectoryStatus(
        "current",
        "cancelled",
        time.monotonic(),
        detail="controller cancelled current goal",
    )
    with pytest.raises(RuntimeError, match="trajectory cancelled"):
        execution.poll()


@pytest.mark.parametrize(
    "submitted,accepted,error",
    [
        (100.029547395, 100.038601006, None),
        (100.001, 100.040, "one replay period"),
        (100.029, 100.051, "handoff deadline"),
    ],
)
def test_confirmation_and_handoff_have_separate_deadlines(
    timed, submitted, accepted, error
):
    from lia_workbench.experiments.expo_rtc_rollout import _TimedExecution
    from lia_policies.pi05_single_franka.protocol import SingleFrankaConfig
    from lia_policies.pi05_single_franka.rtc import TimedPlan
    from lia_robots.core.trajectory_execution import TrajectoryStatus

    client, events, _ = timed
    settings = NS(**vars(SingleFrankaConfig("test://5999", lead_time_s=0.05)))
    settings.control_hz = 30.0
    settings.joint_names = tuple(client.body.info.action_space.semantics.dim_labels)
    policy = NS(settings=settings)
    execution = _TimedExecution(client.body, policy, events.append, lambda: False)
    q = client.body.get_observation().state["joint_pos"]
    plan = TimedPlan(
        np.array([0.0, 0.1]),
        np.array([q, q]),
        0.0,
        {"overlap_s": 0.05},
        np.zeros((2, 7)),
        100.0,
    )
    status = TrajectoryStatus("first", "submitted", submitted)
    execution.pending = plan, status
    client.body.trajectory_status = lambda _: replace(
        status, phase="accepted", accepted_at_s=accepted
    )
    if error:
        with pytest.raises(TimeoutError, match=error):
            execution.poll()
        assert execution.scheduler.active is None
    else:
        execution.poll()
        assert execution.scheduler.active is plan and execution.pending is None
        assert execution.scheduler.sent_at == 100.0
    timing = next(
        e
        for e in events
        if isinstance(e, dict) and e.get("event") == "trajectory_acceptance_timing"
    )
    assert timing["confirmation_s"] == pytest.approx(accepted - submitted)


def test_failed_episode_ack_preserves_connection_and_requires_new_preparation(
    timed, monkeypatch
):
    from unittest.mock import Mock

    client, events, state = timed
    client.recover = Mock()
    client.log = events.append
    preparations = []
    client._prepare = lambda: preparations.append("manual")
    state.reject = True
    result = drive(client, delay=0.01)
    assert result["state"] == "error" and result["stop_confirmed"]
    assert result["episode_recovery_protocol"] == 1
    client.thread.join(1)
    assert any(
        isinstance(e, dict) and e.get("event") == "expo_episode_aborted" for e in events
    )
    before = list(state.submissions)
    with pytest.raises(ValueError, match="identity"):
        call(client, "rtc_abort_ack", episode_id="wrong")
    assert call(client, "rtc_abort_ack", episode_id=client.episode_id) == {
        "accepted": True,
        "stop_confirmed": True,
    }
    assert client.rows == [] and client.status == "acknowledged"
    assert state.submissions == before and preparations == ["manual"]
    client.recover.assert_not_called()
    with pytest.raises(RuntimeError, match="failed recoverable"):
        call(client, "rtc_abort_ack", episode_id=client.episode_id)
    old = client.episode_id
    state.reject = False
    call(client, "reset")
    assert client.episode_id != old and preparations == ["manual", "manual"]
    client.cancel.set()
    client.thread.join(2)


def test_abort_ack_waits_for_operator_and_fresh_stop_confirmation(timed):
    client, events, state = timed
    state.reject = True
    original_status = client.body.trajectory_status

    def status(session):
        if state.submissions:
            client.body.fail_stop = True
        return original_status(session)

    client.body.trajectory_status = status
    calls = []

    def recover(error, stopped, stop_error):
        calls.append((stopped, stop_error))
        assert client.status == "error" and client.body.fail_stop
        client.body.fail_stop = False

    client.recover = recover
    try:
        result = drive(client, delay=0.01)
        assert result["state"] == "error" and not result["stop_confirmed"]
        count = len(state.submissions)
        reply = call(client, "rtc_abort_ack", episode_id=client.episode_id)
        assert calls == [(False, "unconfirmed")]
        assert reply["stop_confirmed"] and client.status == "acknowledged"
        assert len(state.submissions) == count
    finally:
        client.body.fail_stop = False


def test_reset_failure_waits_for_operator_before_retry(rtc):
    client, events = rtc
    sequence = []

    def prepare():
        sequence.append("prepare")
        if len(sequence) == 1:
            raise TimeoutError("home preparation failed")

    def recover(error, stopped, stop_error):
        assert "home preparation failed" in error and stopped and stop_error is None
        assert events[-1] == "stop"
        sequence.append("operator_retry")

    client._prepare, client.recover = prepare, recover
    call(client, "reset")
    assert sequence == ["prepare", "operator_retry", "prepare"]
    assert client.active and client.error is None
    client.cancel.set()
    client.thread.join(2)


@pytest.mark.parametrize("enabled", [False, True])
def test_completed_episode_supports_old_requests_and_compact_negotiation(
    rtc, monkeypatch, enabled
):
    from lia_workbench.experiments.expo_episode_transport import ENCODING

    monkeypatch.setenv("EXPO_RTC_COMPACT_EPISODES", "1" if enabled else "0")
    client, _ = rtc
    observation = {
        "observation/state": np.zeros(7),
        "observation/image": np.zeros((224, 224, 3), np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
    }
    client.rows = [
        dict(observations=observation, next_observations=observation) for _ in range(33)
    ]
    client.episode_id, client.status = "test-upload", "done"
    client.result = dict(success=True, reward_events=[])
    poll = call(client, "rtc_poll")
    assert poll["episode_encodings"] == ([ENCODING] if enabled else [])
    old = call(client, "rtc_episode", episode_id=client.episode_id, offset=0)
    assert "encoding" not in old and len(old["transitions"]) == 8
    if enabled:
        new = call(
            client,
            "rtc_episode",
            episode_id=client.episode_id,
            offset=0,
            encoding=ENCODING,
        )
        assert new["encoding"] == ENCODING and len(new["transitions"]) == 32
        assert len(new["observations"]) == 33
        final = call(
            client,
            "rtc_episode",
            episode_id=client.episode_id,
            offset=32,
            encoding=ENCODING,
        )
        assert len(final["transitions"]) == 1
    with pytest.raises(ValueError, match="encoding"):
        call(
            client,
            "rtc_episode",
            episode_id=client.episode_id,
            offset=0,
            encoding="unknown",
        )


def test_local_actor_refreshes_inference_budget_only_between_episodes(timed):
    client, _, _ = timed
    client.rtc_guidance_protocol = 1
    client.rtc_inference_budget_s = 0.1
    call(client, "reset", rtc_inference_budget_s=0.25)
    assert client.mailbox.metadata["rtc_inference_budget_s"] == 0.25
    assert client.mailbox.durations[0] == 0.25
    with pytest.raises(RuntimeError, match="consumed"):
        call(client, "reset", rtc_inference_budget_s=0.8)
    assert client.rtc_inference_budget_s == 0.25
    client.cancel.set()
    client.mailbox.close()
    client.thread.join(2)

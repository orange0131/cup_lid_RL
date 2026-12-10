import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
from dataclasses import replace
from copy import deepcopy
from sensor_msgs.msg import JointState

from lia_policies.pi05_single_franka.expo_transport import ExpoInferenceMailbox
from lia_policies.pi05_single_franka.sharpa import SharpaConfig
from lia_policies.pi05_single_franka.jev_reward import reward_contract
from lia_robots.robots.devices import sharpa
from lia_robots.teleop.gello_sharpa import GelloSharpaInput
from test_expo_rollout import setup, call
from test_expo_rtc_rollout import rtc, timed


def test_sharpa_reward_and_model_contract_match_learner():
    from single_franka.sharpa_rl import control_contract
    from single_franka.sharpa_model import read_contract

    options = json.loads(
        Path(
            "lia-workbench/lia_workbench/experiments/expo-ft/config.sharpa10000.rl.json"
        ).read_text()
    )
    settings = SharpaConfig(**options["policy"])
    reward = reward_contract(
        json.loads(
            Path("data/rewards/single_franka_two_lid_sharpa.jev.json").read_text()
        )
    )
    assert settings.expo_contract(
        reward,
        episode_steps=options["episode_steps"],
        assisted_steps=options["assisted_episode_steps"],
    ) == control_contract(read_contract(settings.checkpoint_ref), reward)
    assert options["episode_steps"] == options["assisted_episode_steps"] == 3600
    assert settings.max_runtime_s > 120


@pytest.mark.parametrize("steps", [3600, 3601])
def test_sharpa_accepts_two_minutes_and_rejects_longer_episodes(timed, steps):
    from inspect_robots import ActionSemantics, Box
    from lia_workbench.experiments.expo_rtc_rollout import RtcRollout

    old, events, _ = timed
    options = json.loads(
        Path(
            "lia-workbench/lia_workbench/experiments/expo-ft/config.sharpa10000.rl.json"
        ).read_text()
    )
    settings = SharpaConfig(**options["policy"])
    options.update(episode_steps=steps, assisted_episode_steps=steps)
    old.body.info = replace(
        old.body.info,
        control_hz=30.0,
        action_space=Box(
            (29,),
            np.full(29, -4.0),
            np.full(29, 5.0),
            ActionSemantics("joint_pos", dim_labels=settings.joint_names),
        ),
    )
    reward = json.loads(
        Path("data/rewards/single_franka_two_lid_sharpa.jev.json").read_text()
    )
    assert reward["episode_seconds"] == reward["max_episode_seconds"] == 120
    args = dict(
        mode="train",
        body=old.body,
        terminal_judge=NS(client=NS(settings=reward), close=lambda: None),
        model_settings=settings,
    )
    if steps == 3601:
        with pytest.raises(ValueError, match="3600 control steps"):
            RtcRollout(NS(control_hz=30.0), options, **args)
    else:
        client = RtcRollout(NS(control_hz=30.0), options, **args)
        assert client.contract["autonomous_episode_steps"] == 3600
        assert not events
        client.close()


def test_mailbox_requires_unchanged_trained_29d_prefix():
    box = ExpoInferenceMailbox(
        dict(
            contract=dict(physical_action_dim=29),
            rtc_guidance_protocol=1,
            rtc_prefix_protocol=1,
        )
    )
    reference = np.ones((50, 29), np.float32)
    context = dict(
        protocol=1,
        has_previous=True,
        delay_steps=10,
        overlap_steps=40,
        source_inference_id="old",
        reference_actions=reference,
    )
    box.context_provider = lambda *args: context
    receipt, result = dict(source_state_time_s=10.0), []
    worker = threading.Thread(
        target=lambda: result.append(box.infer_with_context({}, receipt))
    )
    worker.start()
    deadline = time.monotonic() + 1
    while box.poll() is None and time.monotonic() < deadline:
        time.sleep(0.001)
    pending = box.poll()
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
    wrong = reference.copy()
    wrong[9, 28] += 0.001
    try:
        with pytest.raises(ValueError, match="committed prefix"):
            box.deliver(pending["request_id"], wrong, info)
        box.deliver(pending["request_id"], reference, info)
        worker.join(1)
        assert result[0]["rtc_prefix"]["prefix_length"] == 10
    finally:
        box.close()
        worker.join(1)


def glove():
    source = GelloSharpaInput.__new__(GelloSharpaInput)
    source.codec, source._lock = sharpa("left"), threading.Lock()
    source._sample = source._error = None
    source.topic = "/teleop/sharpa/left/target"
    source.ros = NS(clock=NS(now_ns=lambda: 10_000_000_000))
    return source


def test_glove_is_named_fresh_input_and_rejects_duplicate_or_stale_joints():
    source = glove()
    message = JointState(
        name=list(source.codec.joints)[::-1], position=list(range(22))[::-1]
    )
    message.header.stamp.sec = 10
    source._on_target(message)
    np.testing.assert_array_equal(source.hand_sample()[0], np.arange(22))
    source.ros.clock.now_ns = lambda: 10_200_000_000
    with pytest.raises(RuntimeError, match="stale"):
        source.hand_sample()
    source = glove()
    message.name[0] = message.name[1]
    source._on_target(message)
    with pytest.raises(ValueError, match="canonical 22"):
        source.hand_sample()


@pytest.mark.parametrize("streamed", [False, True])
def test_sharpa_thirty_hz_clean_prefix_episode_uploads_29d_actions_and_58d_states(
    timed,
    monkeypatch,
    streamed,
):
    from inspect_robots import ActionSemantics, Box, StateSpec, StateField
    from lia_robots.core.embodiment import Model
    from lia_workbench.experiments.expo_rtc_rollout import RtcRollout
    from single_franka.rtc_rollout import collect_episode

    old, events, execution = timed
    body = old.body
    options = json.loads(
        Path(
            "lia-workbench/lia_workbench/experiments/expo-ft/config.sharpa10000.rl.json"
        ).read_text()
    )
    options.update(episode_steps=30, assisted_episode_steps=30)
    if streamed:
        options["inference_stream_uri"] = "test://stream"
    settings = SharpaConfig(**options["policy"])
    body.info = replace(
        body.info,
        control_hz=30.0,
        observation_space=replace(
            body.info.observation_space,
            state=StateSpec((StateField("joint_pos", (29,), "rad"),)),
        ),
        action_space=Box(
            (29,),
            np.full(29, -4.0),
            np.full(29, 5.0),
            ActionSemantics(
                "joint_pos", dim_labels=settings.joint_names, max_step=(1 / 30,) * 29
            ),
        ),
    )
    body.q = (settings.envelope[0] + settings.envelope[1]) / 2
    body.model = Model(
        '<robot name="test">'
        + "".join(f'<joint name="{n}" type="revolute"/>' for n in settings.joint_names)
        + "</robot>",
        (),
    )
    read = body.get_observation
    body.get_observation = lambda: replace(read(), instruction=settings.prompt)
    reward_settings = json.loads(
        Path("data/rewards/single_franka_two_lid_sharpa.jev.json").read_text()
    )

    class Judge:
        client = NS(settings=reward_settings)
        reward_events = []

        def start(self):
            self.origin = time.monotonic()

        def ready(self):
            return False

        def finish(self):
            self.terminal_reward = -0.5
            self.provenance = dict(
                source="human_review",
                label="failure",
                terminal_outcome="failure",
                terminal_reward=-0.5,
                reward_version=reward_settings["reward_version"],
            )
            return "failure"

        def close(self):
            pass

    client = RtcRollout(
        NS(**{**vars(old.cfg), "control_hz": 30.0}),
        options,
        mode="train",
        body=body,
        terminal_judge=Judge(),
        model_settings=settings,
        log=events.append,
    )
    contexts = []
    streams = []
    failures = []

    def answer(pending):
        context = pending["rtc_context"]
        contexts.append(context)
        length = context["delay_steps"] if context["has_previous"] else 0
        actions = context["reference_actions"] if length else np.tile(body.q, (50, 1))
        info = dict(
            protocol=1,
            algorithm="trained_clean_prefix",
            guided=bool(length),
            conditioned=bool(length),
            prefix_length=length,
            source_state_time_s=context["source_state_time_s"],
            source_inference_id=context.get("source_inference_id") if length else None,
        )
        if length:
            info.update(delay_steps=length, overlap_steps=context["overlap_steps"])
        time.sleep(0.025)
        return actions, info

    class Stream:
        def __init__(self, uri, box, contract, epoch, observation, **kwargs):
            assert uri == "test://stream" and epoch["episode_id"] == client.episode_id
            assert observation()["observation"]["observation/state"].shape == (58,)
            self.closed = threading.Event()
            self.box = box
            streams.append(self)

            def work():
                seen = set()
                try:
                    while not self.closed.is_set():
                        pending = box.poll()
                        if pending is not None and pending["request_id"] not in seen:
                            actions, info = answer(pending)
                            box.deliver(pending["request_id"], actions, info)
                            seen.add(pending["request_id"])
                        self.closed.wait(0.001)
                except Exception as error:
                    failures.append(error)
                    box.fail(error)

            self.thread = threading.Thread(target=work)
            self.thread.start()

        def close(self):
            self.closed.set()
            self.box.close()
            self.thread.join(1)

    if streamed:
        from lia_policies.pi05_single_franka import expo_stream

        monkeypatch.setattr(expo_stream, "ExpoStream", Stream)
    try:
        client.handle(
            dict(
                operation="create_env",
                contract=deepcopy(client.contract),
                example_action=np.zeros((1, 29)),
                deferred_reward_protocol=1,
                rtc_guidance_protocol=1,
                rtc_prefix_protocol=1,
                rtc_inference_budget_s=0.08,
                **(
                    dict(rtc_stream_protocol=1, rtc_fixed_prefix_steps=10)
                    if streamed
                    else {}
                ),
            )
        )
        call(
            client,
            "reset",
            **(
                dict(
                    rtc_stream_epoch=dict(
                        episode_id="stream-episode",
                        policy_version=0,
                        policy_run_id="run",
                    )
                )
                if streamed
                else {}
            ),
        )
        answered = set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = call(client, "rtc_poll")
            if state["state"] != "running":
                break
            pending = state["inference"]
            if streamed:
                assert pending is None
            if pending is None or pending["request_id"] in answered:
                time.sleep(0.002)
                continue
            actions, info = answer(pending)
            call(
                client,
                "rtc_result",
                episode_id=client.episode_id,
                request_id=pending["request_id"],
                actions=actions,
                rtc_guidance=info,
            )
            answered.add(pending["request_id"])
        assert state["state"] == "done", state
        assert not failures
        assert all(s.closed.is_set() for s in streams)
        episode = collect_episode(
            NS(
                _call_operation=lambda op, fields: client.handle(
                    dict(operation=op, **fields)
                )
            ),
            "single_franka_cap",
            lambda _: pytest.fail("completed episode must not infer"),
            control_contract=client.contract,
            task_reward=client.contract["task_reward"],
        )
        assert len(episode["transitions"]) == 30
        assert any(c["has_previous"] for c in contexts)
        assert all(
            np.asarray(r["actions"]).shape == (29,)
            and np.asarray(r["observations"]["observation/state"]).shape == (58,)
            for r in episode["transitions"]
        )
        assert np.median(
            np.diff([r["source_time"] for r in episode["transitions"]])
        ) == pytest.approx(1 / 30, abs=0.01)
    finally:
        client.close()

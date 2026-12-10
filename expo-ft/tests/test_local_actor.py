import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from single_franka.local_actor import ActorBridge


def test_connect_learner_does_not_forward_ping_to_older_socket_api(monkeypatch):
    from single_franka import local_actor

    calls = []

    def older(uri, *, compression, max_size, open_timeout, **socket_options):
        if socket_options:
            raise TypeError("unexpected socket option")
        calls.append((uri, compression, max_size, open_timeout))
        return "connected"

    monkeypatch.setattr(local_actor, "connect", older)
    assert local_actor.connect_learner("ws://127.0.0.1:8102") == "connected"
    assert calls == [("ws://127.0.0.1:8102", None, None, 10)]


def test_connect_learner_disables_keepalive_when_library_supports_it(monkeypatch):
    from single_franka import local_actor

    calls = []

    def modern(uri, *, ping_interval=20, **options):
        calls.append((uri, ping_interval, options))
        return "connected"

    monkeypatch.setattr(local_actor, "connect", modern)
    assert local_actor.connect_learner("ws://127.0.0.1:8102") == "connected"
    assert calls == [
        (
            "ws://127.0.0.1:8102",
            None,
            dict(compression=None, max_size=None, open_timeout=10),
        )
    ]


def test_inference_requests_never_cross_learner_link_and_upload_waits_for_completion(
    tmp_path,
):
    context = dict(protocol=1, has_previous=False)
    answered = []
    requests = []
    closed = []

    class Downstream:
        def _call_operation(self, operation, fields):
            requests.append(operation)
            if operation == "rtc_poll":
                if not answered:
                    return dict(
                        state="running",
                        episode_id="episode",
                        count=0,
                        inference=dict(
                            request_id="request", observation={}, rtc_context=context
                        ),
                    )
                return dict(state="done", episode_id="episode", count=1)
            if operation == "rtc_result":
                answered.append(fields)
                return {"accepted": True}
            return {"transitions": []}

        def close(self):
            closed.append(True)

    class Policy:
        last_rtc_info = dict(
            guided=False, delay_steps=0, overlap_steps=0, selected_candidate=0
        )

        def __call__(self, observation, *, rtc_context):
            assert rtc_context is context
            return np.zeros((50, 7), np.float32)

    bridge = ActorBridge(
        Policy(), NS(control_contract=NS(to_dict=lambda: {})), Downstream(), tmp_path
    )
    bridge.receiver.version, bridge.receiver.run_id = 0, "run"
    bridge.env_id = "env"
    bridge.work()
    state = bridge.handle(dict(operation="rtc_poll", env_id="env"))
    assert state["inference"] is None and state["state"] == "done"
    assert answered[0]["rtc_guidance"] == Policy.last_rtc_info
    assert bridge.inference_calls == 1
    assert bridge.handle(dict(operation="rtc_episode", env_id="env")) == {
        "transitions": []
    }
    bridge.close()
    assert closed


def test_no_weight_transfer_during_episode_and_no_reset_before_policy(tmp_path):
    bridge = ActorBridge(
        None,
        NS(control_contract=NS(to_dict=lambda: {})),
        NS(close=lambda: None),
        tmp_path,
    )
    with pytest.raises(RuntimeError, match="complete policy"):
        bridge.handle(dict(operation="reset", env_id="env"))
    stop = threading.Event()
    bridge.thread = threading.Thread(target=lambda: stop.wait(2))
    bridge.thread.start()
    try:
        with pytest.raises(RuntimeError, match="during motion"):
            bridge.handle(dict(operation="policy_begin", manifest={}))
    finally:
        stop.set()
        bridge.thread.join()


def test_robot_episode_error_preserves_actor_and_forwards_stop_ack(tmp_path):
    from unittest.mock import Mock

    replies = iter([
        dict(state="error", episode_id="broken", error="acceptance timeout",
             episode_recovery_protocol=1, stop_confirmed=True),
        dict(accepted=True, stop_confirmed=True),
    ])
    downstream = NS(_call_operation=Mock(side_effect=lambda *args: next(replies)), close=Mock())
    bridge = ActorBridge(
        None, NS(control_contract=NS(to_dict=lambda: {})), downstream, tmp_path
    )
    bridge.receiver.version = 0
    bridge.env_id = "env"
    bridge.work()
    state = bridge.handle(dict(operation="rtc_poll", env_id="env"))
    assert state["state"] == "error" and state["episode_recovery_protocol"] == 1
    downstream.close.assert_not_called()
    response = bridge.handle(dict(operation="rtc_abort_ack", env_id="env", episode_id="broken"))
    assert response == dict(accepted=True, stop_confirmed=True)
    assert downstream._call_operation.call_args.args[0] == "rtc_abort_ack"
    downstream.close.assert_not_called()


def test_stream_validation_uses_same_gpu_worker_as_inference(tmp_path):
    calls = []

    class Policy:
        clean_prefix = True
        observation = {}
        last_rtc_info = {}

        def __call__(self, observation, *, rtc_context, warmup):
            calls.append(threading.get_ident())
            return np.zeros((50, 29), np.float32)

    bridge = ActorBridge(
        Policy(),
        NS(control_contract=NS(to_dict=lambda: {})),
        NS(close=lambda: None),
        tmp_path,
        stream_port=0,
    )
    try:
        result = bridge.handle(dict(operation="actor_validate"))
        assert result["actions"].shape == (50, 29)
        assert calls == [bridge.stream.worker.ident]
    finally:
        bridge.close()


@pytest.mark.parametrize("dim", [7, 29])
@pytest.mark.parametrize("abort_first", [False, True])
def test_two_episodes_and_policy_reuse_over_real_websocket(tmp_path, dim, abort_first):
    from websockets.sync.client import connect
    from openpi_client import msgpack_numpy
    from expo_ft.env.env_client import EnvClient
    from single_franka.policy_transfer import send_policy
    from single_franka.rtc_rollout import collect_episode

    obs = {
        "observation/state": np.zeros(58 if dim == 29 else 7, np.float32),
        "observation/image": np.zeros((224, 224, 3), np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
    }
    contract = dict(physical_action_dim=29, raw_state_dim=58) if dim == 29 else {}
    task = NS(
        control_contract=NS(to_dict=lambda: contract), language_instruction="task"
    )
    calls = []

    class Downstream:
        def create_env(self, request):
            assert request["rtc_guidance_protocol"] == 1
            assert len(request["example_action"][0]) == dim
            calls.append("create")
            return "single_franka_cap", "task"

        def _call_operation(self, operation, fields):
            if operation == "reset":
                self.answered = False
                self.episode = "ep" + str(calls.count("reset"))
                calls.append("reset")
                return dict(observation=obs, done=False, episode_id=self.episode)
            if operation == "rtc_poll":
                if abort_first and self.episode == "ep0":
                    return dict(episode_id=self.episode, state="error", error="acceptance timeout",
                                episode_recovery_protocol=1, stop_confirmed=True)
                return dict(
                    episode_id=self.episode,
                    state="done" if self.answered else "running",
                    count=2,
                    inference=None
                    if self.answered
                    else dict(
                        request_id=self.episode,
                        observation=obs,
                        rtc_context=dict(protocol=1, has_previous=False),
                    ),
                )
            if operation == "rtc_result":
                self.answered = True
                return dict(accepted=True)
            if operation == "rtc_episode":
                rows = [
                    dict(
                        observations=obs,
                        next_observations=obs,
                        actions=np.zeros(dim),
                        source_time=1 + i * 0.05,
                        rewards=float(i == 1),
                        dones=i == 1,
                        masks=float(i != 1),
                        is_hil=False,
                        action_metadata=dict(control_source="policy"),
                    )
                    for i in range(2)
                ]
                return dict(
                    episode_id=self.episode,
                    offset=0,
                    total=2,
                    transitions=rows,
                    success=True,
                    human_assisted=False,
                    reward_events=[],
                )
            calls.append(operation)
            return dict(accepted=True, stop_confirmed=True) if operation == "rtc_abort_ack" else {}

        def close(self):
            calls.append("close")

    class Policy:
        rtc_inference_budget_s = 0.1
        last_rtc_info = dict(
            protocol=1,
            algorithm="original_rtc_vjp_soft_mask",
            guided=False,
            delay_steps=0,
            overlap_steps=0,
            selected_candidate=0,
        )

        def install(self, params, manifest):
            assert set(params) == {"vla", "encoder", "editor", "critic"}
            calls.append(("version", manifest["version"]))
            return {}

        def __call__(self, observation, *, rtc_context):
            return np.zeros((50, dim), np.float32)

    class Params:
        def filter(self, filter):
            return NS(to_pure_dict=lambda: {"a": np.ones(2, np.float32)})

    fake_agent = NS(
        actor_train_state=NS(params=Params()),
        actor=NS(train_config=NS(trainable_filter=None)),
        batch_encoder=NS(params={"a": np.ones(2, np.float32)}),
        edit_actor=NS(params={"a": np.ones(2, np.float32)}),
        target_critic=NS(params={"a": np.ones(2, np.float32)}),
    )
    bridge = ActorBridge(Policy(), task, Downstream(), tmp_path)
    learner = EnvClient("127.0.0.1", 0, strict_rpc=True)
    learner._ensure_server()
    port = learner._server.socket.getsockname()[1]
    failures = []

    def remote():
        try:
            env, prompt = learner.create_env(
                dict(contract=contract, external_actor_protocol=1)
            )
            assert prompt == "task"
            hashes = {}
            for version in (0, 1):
                sent = send_policy(
                    learner._call_operation,
                    fake_agent,
                    version=version,
                    contract=contract,
                    settings={},
                    run_id="run",
                    fingerprints=hashes,
                )
                assert sent["bytes"] == (32 if version == 0 else 0)
                learner.reset(env)

                def forbidden(*args, **kwargs):
                    raise AssertionError("server must not perform rollout inference")

                episode = collect_episode(
                    learner, env, forbidden, control_contract=contract or None
                )
                if abort_first and version == 0:
                    assert episode["aborted"] and "transitions" not in episode
                    response = learner._call_operation(
                        "rtc_abort_ack", dict(env_id=env, episode_id=episode["episode_id"])
                    )
                    assert response["accepted"] and response["stop_confirmed"]
                    learner.reset(env)
                    episode = collect_episode(learner, env, forbidden, control_contract=contract or None)
                assert len(episode["transitions"]) == 2
                learner._call_operation(
                    "rtc_ack", dict(env_id=env, episode_id=episode["episode_id"])
                )
        except BaseException as error:
            failures.append(error)
        finally:
            learner.close()

    worker = threading.Thread(target=remote)
    worker.start()
    packer = msgpack_numpy.Packer()
    try:
        with connect(
            f"ws://127.0.0.1:{port}", compression=None, max_size=None
        ) as socket:
            for raw in socket:
                response = bridge.handle(msgpack_numpy.unpackb(raw))
                socket.send(packer.pack(response))
    finally:
        bridge.close()
        worker.join(5)
    assert not worker.is_alive() and not failures, failures
    assert calls.count("create") == 1 and calls.count("reset") == 2 + int(abort_first)
    assert calls.count("rtc_abort_ack") == int(abort_first)
    assert ("version", 0) in calls and ("version", 1) in calls

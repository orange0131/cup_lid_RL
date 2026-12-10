from types import SimpleNamespace as NS

import numpy as np
import pytest

from expo_ft.env.env_client import EnvClient
from single_franka.rtc_rollout import collect_episode


def test_old_client_cannot_silently_disable_original_rtc():
    client = EnvClient.__new__(EnvClient)
    client._call_operation = lambda operation, request: dict(
        env_id="env", task_description="task"
    )
    with pytest.raises(RuntimeError, match="original RTC guidance"):
        client.create_env(dict(rtc_guidance_protocol=1))
    assert client.create_env({}) == ("env", "task")


def test_collection_requires_negotiated_context():
    client = NS(
        _call_operation=lambda operation, request: dict(
            episode_id="episode",
            state="running",
            inference=dict(request_id="one", observation={}),
        )
    )
    policy = NS(rtc_guidance_enabled=True)
    with pytest.raises(RuntimeError, match="context missing"):
        collect_episode(client, "env", policy)


def test_collection_passes_context_and_acknowledges_exact_guidance():
    operations = []
    context = dict(protocol=1, has_previous=False)

    class Policy:
        rtc_guidance_enabled = True
        last_rtc_info = dict(
            protocol=1, algorithm="original_rtc_vjp_soft_mask", guided=False
        )

        def __call__(self, obs, *, rtc_context):
            assert rtc_context is context and obs == {"input": True}
            return np.zeros((50, 7), np.float32)

    def operation(name, request):
        operations.append(name)
        if name == "rtc_result":
            assert request["rtc_guidance"] == Policy.last_rtc_info
            return {}
        if len(operations) == 1:
            return dict(
                episode_id="episode",
                state="running",
                inference=dict(
                    request_id="one", observation={"input": True}, rtc_context=context
                ),
            )
        return dict(
            episode_id="episode", state="discarded", discard_reason="offline_fixture"
        )

    result = collect_episode(NS(_call_operation=operation), "env", Policy())
    assert result["discarded"] and operations == ["rtc_poll", "rtc_result", "rtc_poll"]

from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from inspect_robots import ActionSemantics, Box, EmbodimentInfo, ObservationSpace
from inspect_robots.types import Observation, StepResult

from lia_policies.pi05_single_franka.protocol import JOINT_NAMES, PROMPT
from lia_workbench.experiments.expo_rollout import Rollout


@pytest.fixture
def setup(tmp_path):
    norm = tmp_path / "assets/cup_insert_v1_20hz_300ep/norm_stats.json"
    norm.parent.mkdir(parents=True)
    norm.write_text("{}")
    events = []

    class Body:
        clock = NS(now_ns=lambda: 10_000_000_000)
        info = EmbodimentInfo(
            "single",
            Box(
                (7,),
                np.full(7, -4.0),
                np.full(7, 5.0),
                ActionSemantics(
                    "joint_pos", dim_labels=JOINT_NAMES, max_step=(0.025,) * 7
                ),
            ),
            ObservationSpace(),
            control_hz=20.0,
        )

        def __init__(self):
            self.q = np.array([0.0, 0.5, -0.5, -1.5, -1.0, 2.5, 1.5])
            self.fail_stop = False

        def get_observation(self):
            return Observation(
                images={
                    "cam0": np.zeros((10, 16, 3), np.uint8),
                    "cam1": np.zeros((6, 8, 3), np.uint8),
                },
                state={"joint_pos": self.q.copy()},
                state_time=10.0,
                image_times={"cam0": 10.0, "cam1": 10.0},
                instruction=PROMPT,
            )

        def reset(self, scene):
            events.append("reset")
            return self.get_observation()

        def step(self, action):
            events.append("step")
            self.q = action.data.copy()
            return StepResult(self.get_observation())

        def stop(self):
            events.append("stop")
            if self.fail_stop:
                raise RuntimeError("unconfirmed")

        def close(self):
            events.append("close")

    body = Body()
    cfg = NS(startup_timeout_s=0.1)
    options = {"policy": {"checkpoint_ref": str(tmp_path)}, "episode_steps": 5}
    return body, cfg, options, events


def create(client):
    return client.handle(
        {
            "operation": "create_env",
            "contract": deepcopy(client.contract),
            "example_action": np.zeros((1, 7)),
            "deferred_reward_protocol": 1,
        }
    )


def call(client, operation, **extra):
    return client.handle(
        {"operation": operation, "env_id": "single_franka_cap", **extra}
    )


@pytest.mark.parametrize("step", [5999, 12000])
def test_rtc_contract_uses_selected_checkpoint_identity(setup, step):
    from pathlib import Path

    body, cfg, options, events = setup
    options["local_rtc"] = True
    options["policy"]["asset_id"] = "cup_insert_v1_20hz_300ep"
    identity_path = (
        Path(options["policy"]["checkpoint_ref"]) / "deployment_identity.json"
    )
    identity = dict(
        artifact_name=f"checkpoint {step}",
        run_metadata={
            "pi05-plan.json": {
                "values": dict(
                    action_semantics="delta",
                    rtc_max_delay=10,
                    action_horizon=50,
                    asset_id=options["policy"]["asset_id"],
                )
            }
        },
    )
    identity_path.write_text(json.dumps(identity))
    client = Rollout(cfg, options, mode="shadow", body=body, source=body)
    assert client.contract["profile"] == "single_franka_cap_rtc_v1"
    assert (
        client.contract["checkpoint_identity_sha256"]
        == hashlib.sha256(identity_path.read_bytes()).hexdigest()
    )
    identity["run_metadata"]["pi05-plan.json"]["values"]["asset_id"] = "wrong-norm"
    identity_path.write_text(json.dumps(identity))
    with pytest.raises(ValueError, match="normalization asset"):
        Rollout(cfg, options, mode="shadow", body=body, source=body)


def test_shadow_reads_and_records_proposals_without_reset_stop_or_step(setup):
    body, cfg, options, events = setup
    client = Rollout(
        cfg, options, mode="shadow", body=body, source=body, log=events.append
    )
    create(client)
    call(client, "reset")
    response = call(client, "get_observation")
    assert response["observation"]["observation/image"].shape == (224, 224, 3)
    with pytest.raises(RuntimeError, match="shadow"):
        call(client, "step", action=np.zeros(7))
    result = call(client, "shadow_result", actions=np.zeros((50, 7)))
    assert result["motion_commands_sent"] == 0
    client.close()
    assert "reset" not in events and "step" not in events and "stop" not in events
    assert "close" in events


@pytest.mark.parametrize(
    "field,value",
    [
        ("physical_action_dim", 12),
        ("control_hz", 10.0),
        ("normalization_sha256", "bad"),
        ("mode", "train"),
    ],
)
def test_contract_mismatch_refuses_before_any_hardware_operation(setup, field, value):
    body, cfg, options, events = setup
    client = Rollout(cfg, options, mode="shadow", body=body, source=body)
    contract = deepcopy(client.contract)
    contract[field] = value
    with pytest.raises(ValueError, match="contract"):
        client.handle(
            {
                "operation": "create_env",
                "contract": contract,
                "example_action": np.zeros((1, 7)),
            }
        )
    assert events == []


def test_training_requires_explicit_reward(setup):
    body, cfg, options, events = setup
    with pytest.raises(ValueError, match="reward"):
        Rollout(cfg, options, mode="train", body=body)
    assert events == []


def test_rollout_returns_actual_limited_target_and_one_shot_reward(setup):
    body, cfg, options, events = setup
    client = Rollout(
        cfg,
        options,
        mode="train",
        body=body,
        reward=lambda: "success",
        log=events.append,
    )
    create(client)
    call(client, "reset")
    current = body.q.copy()
    result = call(client, "step", action=current + 1.0)
    np.testing.assert_allclose(result["action"], current + 0.025)
    result = call(client, "get_observation")
    assert result["done"] and result["success"] and result["reward"] == 1.0
    assert call(client, "get_info_for_step")["reward"] == 0.0
    with pytest.raises(RuntimeError, match="active episode"):
        call(client, "step", action=current)
    client.close()
    assert events[-1] == "close"


def test_abort_does_not_become_failure_reward_and_unconfirmed_stop_closes_body(setup):
    body, cfg, options, events = setup
    client = Rollout(
        cfg, options, mode="train", body=body, reward=lambda: "abort", log=events.append
    )
    create(client)
    call(client, "reset")
    call(client, "step", action=body.q)
    with pytest.raises(RuntimeError, match="excluded"):
        call(client, "get_observation")
    assert not any(
        isinstance(e, dict) and e.get("event") == "expo_reward" for e in events
    )
    body.fail_stop = True
    with pytest.raises(RuntimeError, match="unconfirmed"):
        client.close()
    assert events[-1] == "close"
    assert any(
        isinstance(e, dict) and e.get("event") == "stop" and not e["confirmed"]
        for e in events
    )


def test_jev_stops_before_waiting_and_delivers_terminal_reward_once(setup):
    body, cfg, options, events = setup

    class Judge:
        def start(self):
            events.append("judge_start")

        def ready(self):
            return True

        def finish(self):
            assert "stop" in events
            events.append("judge_finish")
            return "success"

        def close(self):
            events.append("judge_close")

    client = Rollout(cfg, options, mode="train", body=body, terminal_judge=Judge())
    create(client)
    call(client, "reset")
    call(client, "step", action=body.q)
    result = call(client, "get_observation")
    assert result["done"] and result["success"] and result["reward"] == 1
    assert events.index("stop") < events.index("judge_finish")
    assert call(client, "get_info_for_step")["reward"] == 0
    client.close()
    assert "judge_close" in events


def test_jev_unknown_is_an_error_after_stopping_not_a_zero_reward(setup):
    body, cfg, options, events = setup

    class Judge:
        def start(self):
            pass

        def ready(self):
            return True

        def finish(self):
            assert "stop" in events
            raise RuntimeError("unknown outcome")

        def close(self):
            pass

    client = Rollout(cfg, options, mode="train", body=body, terminal_judge=Judge())
    create(client)
    call(client, "reset")
    call(client, "step", action=body.q)
    with pytest.raises(RuntimeError, match="unknown"):
        call(client, "get_observation")
    assert not client.done
    client.close()


def test_weighted_terminal_reward_reaches_rollout_wire_without_becoming_binary(setup):
    body, cfg, options, events = setup
    judge = NS(
        start=lambda: None,
        ready=lambda: True,
        finish=lambda: "success",
        close=lambda: None,
        terminal_reward=0.73,
    )
    client = Rollout(cfg, options, mode="train", body=body, terminal_judge=judge)
    create(client)
    call(client, "reset")
    call(client, "step", action=body.q)
    packet = call(client, "get_observation")
    assert packet["success"] and packet["reward"] == 0.73
    assert call(client, "get_info_for_step")["reward"] == 0
    client.close()


def test_episode_reset_clears_old_command_deadline(setup):
    body, cfg, options, events = setup
    client = Rollout(cfg, options, mode="train", body=body, reward=lambda: "success")
    create(client)
    call(client, "reset")
    call(client, "step", action=body.q)
    call(client, "get_observation")
    assert client.last_command_at is not None
    call(client, "reset")
    assert client.last_command_at is None
    client.close()


def test_milestones_map_to_source_action_times_and_are_sent_once(setup):
    body, cfg, options, events = setup
    now = [10.0]
    body.clock = NS(now_ns=lambda: round(now[0] * 1e9))

    class Judge:
        origin = 9.0
        reward_events = [
            {"event_id": "lift", "episode_seconds": 1.025, "reward": 0.1},
            {"event_id": "at_cup", "episode_seconds": 1.075, "reward": 0.2},
        ]

        def start(self):
            pass

        def ready(self):
            return len(client.step_source_times) == 3

        def finish(self):
            assert "stop" in events
            return "failure"

        def close(self):
            pass

    client = Rollout(cfg, options, mode="train", body=body, terminal_judge=Judge())
    create(client)
    call(client, "reset")
    for t in [10, 10.05, 10.1]:
        now[0] = t
        call(client, "step", action=body.q)
        result = call(client, "get_observation")
    assert result["done"] and not result["success"] and result["reward"] == 0
    assert [(e["transition_index"], e["reward"]) for e in result["reward_events"]] == [
        (0, 0.1),
        (1, 0.2),
    ]
    assert call(client, "get_observation")["reward_events"] == []
    call(client, "reset")
    assert not client.reward_events and not client.step_source_times
    client.close()


def test_old_server_cannot_silently_drop_milestone_rewards(setup):
    body, cfg, options, events = setup
    client = Rollout(cfg, options, mode="train", body=body, terminal_judge=object())
    with pytest.raises(ValueError, match="deferred reward"):
        client.handle(
            {
                "operation": "create_env",
                "contract": deepcopy(client.contract),
                "example_action": np.zeros((1, 7)),
            }
        )
    assert events == []

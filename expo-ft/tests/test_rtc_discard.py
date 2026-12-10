import ast
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from single_franka.rtc_rollout import collect_episode


@pytest.mark.parametrize("aborted", [False, True])
def test_unknown_episode_skips_replay_and_training_then_acknowledges_and_resets(aborted):
    calls = []

    def operation(name, fields):
        calls.append((name, fields))
        if name == "rtc_poll":
            return dict(
                episode_id="uncertain",
                state="error" if aborted else "discarded",
                discard_reason="low confidence",
                error="trajectory acceptance timed out" if aborted else None,
                episode_recovery_protocol=1,
                stop_confirmed=False,
            )
        assert name == ("rtc_abort_ack" if aborted else "rtc_discard_ack")
        return {"accepted": True, "stop_confirmed": True}

    tree = ast.parse((Path(__file__).parents[1] / "train_pi_robo_async.py").read_text())
    branch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "local_rtc"
        and any(
            isinstance(child, ast.Name) and child.id == "collect_episode"
            for child in ast.walk(node)
        )
    )
    wrapper = ast.parse("for _ in range(1):\n    pass\n")
    wrapper.body[0].body = [branch]
    ast.fix_missing_locations(wrapper)
    env = NS(
        client=NS(_call_operation=operation), env_id="single_franka_cap", reset=Mock()
    )
    sink = NS(
        record_log=Mock(),
        record_transition=Mock(
            side_effect=AssertionError("unknown data must not enter replay")
        ),
    )
    episode_log = NS(reset=Mock())
    batch_processor = NS(
        on_episode_done=Mock(
            side_effect=AssertionError("unknown is not success or failure")
        )
    )
    namespace = dict(
        local_rtc=True,
        env=env,
        sink=sink,
        episode_log=episode_log,
        batch_processor=batch_processor,
        sample_local_rtc=Mock(
            side_effect=AssertionError("discarded episode must not infer")
        ),
        FLAGS=NS(config_task=NS(auto_reset_steps=400)),
        logging=Mock(),
        start_step=0,
        rtc_total_steps=400,
    )
    exec(compile(wrapper, "<actual RTC training branch>", "exec"), namespace)
    assert [name for name, _ in calls] == ["rtc_poll", "rtc_abort_ack" if aborted else "rtc_discard_ack"]
    env.reset.assert_called_once_with()
    episode_log.reset.assert_called_once_with()
    sink.record_transition.assert_not_called()
    batch_processor.on_episode_done.assert_not_called()
    assert namespace["rtc_total_steps"] == 400


def test_robot_fault_still_aborts_instead_of_being_discarded():
    client = NS(
        _call_operation=lambda *args: dict(
            episode_id="fault", state="error", error="stop unconfirmed"
        )
    )
    with pytest.raises(RuntimeError, match="stop unconfirmed"):
        collect_episode(client, "single_franka_cap", Mock())


def test_intervention_pages_preserve_sources_and_assisted_success():
    import numpy as np
    from single_franka.rtc_rollout import validate_episode

    observation = {"observation/state": np.zeros(7), "observation/image": np.zeros((224, 224, 3), dtype=np.uint8), "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8)}
    sources = ["policy", "acquiring", "human", "hold", "policy"]
    rows = [dict(observations=observation, next_observations=observation, actions=np.zeros(7), source_time=10 + i * 0.05, dones=i == 4, masks=float(i != 4), rewards=float(i == 4), is_hil=source == "human", action_metadata={"control_source": source, "control_epoch": i}) for i, source in enumerate(sources)]
    def operation(name, fields):
        if name == "rtc_poll":
            return dict(episode_id="assisted", state="done", count=len(rows))
        assert name == "rtc_episode"
        return dict(episode_id="assisted", offset=0, total=len(rows), transitions=rows, success=True, human_assisted=True, reward_events=[])
    result = collect_episode(NS(_call_operation=operation), "single_franka_cap", Mock())
    assert result["human_assisted"] and result["success"]
    assert sum(row["is_hil"] for row in result["transitions"]) == 1
    def mislabelled_operation(name, fields):
        response = operation(name, fields)
        if name == "rtc_episode":
            response["human_assisted"] = False
        return response
    with pytest.raises(ValueError, match="autonomous success"):
        collect_episode(NS(_call_operation=mislabelled_operation), "single_franka_cap", Mock())
    rows[2]["is_hil"] = False
    with pytest.raises(ValueError, match="control source"):
        validate_episode(rows, True)


@pytest.mark.parametrize('count', [400, 1200, 1201])
def test_sixty_second_episode_is_paginated_and_bounded(count):
    import numpy as np
    observation = {'observation/state': np.zeros(7), 'observation/image': np.zeros((224, 224, 3), np.uint8), 'observation/wrist_image': np.zeros((224, 224, 3), np.uint8)}
    offsets = []
    def operation(name, fields):
        if name == 'rtc_poll':
            return dict(episode_id='long', state='done', count=count)
        offset = fields['offset']
        offsets.append(offset)
        rows = [dict(observations=observation, next_observations=observation, actions=np.zeros(7), source_time=10+i/20, dones=i==count-1, masks=float(i!=count-1), rewards=float(i==count-1), is_hil=True, action_metadata={'control_source':'human'}) for i in range(offset, min(offset+8, count))]
        return dict(episode_id='long', offset=offset, total=count, transitions=rows, success=True, human_assisted=True, reward_events=[dict(event_id='at_cup', transition_index=count-20, reward=0.2)])
    client = NS(_call_operation=operation)
    if count > 1200:
        with pytest.raises(ValueError, match='bounded episode length'):
            collect_episode(client, 'single_franka_cap', Mock(), max_steps=1200)
        assert not offsets
    else:
        result = collect_episode(client, 'single_franka_cap', Mock(), max_steps=1200)
        assert len(result['transitions']) == count
        assert offsets == list(range(0, count, 8))
        assert result['transitions'][-1]['dones']
        assert not any(row['dones'] for row in result['transitions'][:-1])
        assert result['reward_events'][0]['transition_index'] == count-20


@pytest.mark.parametrize('capacity,passes', [(1000, False), (1200, False), (2400, True)])
def test_replay_capacity_must_preserve_complete_long_episode(capacity, passes):
    tree = ast.parse((Path(__file__).parents[1] / 'train_pi_robo_async.py').read_text())
    branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If) and any(isinstance(child, ast.Constant) and child.value == 'replay_capacity must exceed the longest RTC episode to preserve success labels' for child in ast.walk(node)))
    code = compile(ast.fix_missing_locations(ast.Module(body=[branch], type_ignores=[])), '<capacity guard>', 'exec')
    scope = dict(FLAGS=NS(config_task=NS(local_rtc=True, max_episode_steps=1200, auto_reset_steps=400), replay_capacity=capacity))
    if passes:
        exec(code, scope)
    else:
        with pytest.raises(ValueError, match='longest RTC episode'):
            exec(code, scope)

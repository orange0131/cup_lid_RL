import ast
from contextlib import nullcontext
from collections import deque
from dataclasses import dataclass, replace
import logging
import importlib.util
import sys
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

# This controller is CPU-only; avoid utils.__init__ importing the JAX training stack.
spec = importlib.util.spec_from_file_location(
    "checkpoint_requests_tested", Path(__file__).parents[1] / "expo_ft/utils/checkpoint_requests.py"
)
control = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = control
spec.loader.exec_module(control)
CheckpointRequests, wait_with_checkpoints = control.CheckpointRequests, control.wait_with_checkpoints
schedule_spec = importlib.util.spec_from_file_location(
    "update_schedule_tested", Path(__file__).parents[1] / "expo_ft/utils/update_schedule.py"
)
schedule_module = importlib.util.module_from_spec(schedule_spec)
schedule_spec.loader.exec_module(schedule_module)


@pytest.mark.parametrize("paused,scheduled,external_actor", [(False, False, False), (True, False, False), (False, True, False), (False, True, True), (False, "batch", True)])
def test_actual_worker_saves_without_another_inference_or_episode(paused, scheduled, external_actor, tmp_path):
    """Execute the production worker with CPU stubs; never load JAX or a robot."""
    tree = ast.parse((Path(__file__).parents[1] / "train_pi_robo_async.py").read_text())
    worker = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_update_worker")
    condition = threading.Condition()
    checkpoints = CheckpointRequests(condition)
    batch_mode = scheduled == "batch"
    schedule = (schedule_module.EpisodeUpdateSchedule(condition, 0, episodes_per_batch=20, updates_per_batch=20)
                if batch_mode else schedule_module.EpisodeUpdateSchedule(condition, 20) if scheduled else None)
    if batch_mode:
        for _ in range(19):
            schedule.add_episode(2700, ready=True)
    elif schedule is not None:
        schedule.add_episode(60, ready=True)
    (tmp_path / "400").mkdir()
    stopped, enabled, episode, reached_wait = (threading.Event() for _ in range(4))
    enabled.set()
    old_cache = object()
    published = [old_cache]
    cache_allocations = []

    @dataclass
    class Agent:
        version: int = 0
        rng: int = 0
        _infer_cache: object = None

        def replace(self, **changes):
            return replace(self, **changes)

        def update(self, *args, **kwargs):
            assert kwargs["cache_infer"] is False
            reached_wait.set()
            return replace(self, version=self.version + 1), {}

        def cache_infer_params(self):
            assert published[0] is None
            cache_allocations.append(self.version)
            return replace(self, _infer_cache=object())

    def batch(_):
        if paused:
            time.sleep(0.01)
        return {}, {}, 0

    def record_log(_, metrics):
        if "training/num_updates" in metrics:
            assert metrics["training/vla_expert_samples"] == 16
            assert metrics["training/vla_online_success_samples"] == 48
        if metrics.get("training/update_paused") == 1:
            reached_wait.set()

    saves = []
    manager = NS(wait_until_finished=Mock(), all_steps=lambda: [400])
    def fake_save_checkpoint(manager, learner, step, **kwargs):
        saves.append((step, learner.version, learner._infer_cache))
        return True
    scope = dict(
        external_actor=external_actor, _learner_initial=[Agent()] if external_actor else [],
        _schedule=schedule, checkpoint_dir_path=tmp_path, agent=Agent(), jax=NS(random=NS(PRNGKey=lambda seed: seed), device_put=lambda rng, _: rng),
        expert_settings=dict(expert_batch_size=16, online_success_batch_size=48),
        FLAGS=NS(seed=0, config=NS(model_cls="EXPOLearner"), ep_timeout_secs=0.001 if paused else 0, utd_ratio=1),
        time=time, logging=logging, deque=deque, np=np, replicated_sharding=None,
        _publish_condition=condition, _published=published, _stop_event=stopped,
        _can_update=enabled, _episode_done=episode, _env_step=[400], _update_count=[0], _update_error=[None],
        _checkpoints=checkpoints, wait_with_checkpoints=wait_with_checkpoints,
        buffer_lock=threading.Lock(), batch_processor=NS(update_blocked_reason=lambda: None, next_batch=batch,
            actor_batch_info=dict(vla_expert_samples=16, vla_online_success_samples=48)),
        get_batch_info=lambda _: {}, sink=NS(record_log=record_log), checkpoint_manager=manager,
        save_checkpoint=fake_save_checkpoint,
        phase=lambda *args, **kwargs: nullcontext(), timing_recorder=None,
    )
    exec(compile(ast.Module(body=[worker], type_ignores=[]), "<production update worker>", "exec"), scope)
    thread = threading.Thread(target=scope["_update_worker"], daemon=True)
    thread.start()
    try:
        if batch_mode:
            checkpoints.save(400, timeout=2)
            assert saves == [(400, 0, None)]
            assert not reached_wait.is_set() and published[0] is old_cache
            schedule.add_episode(2700, ready=True)
        assert reached_wait.wait(2)
        if scheduled:
            schedule.wait(lambda: None)
        checkpoints.save(400, timeout=2)
        expected_updates = 20 if batch_mode else 3 if scheduled else (0 if paused else 1)
        assert saves == ([(400, 0, None)] if batch_mode else []) + [(400, expected_updates, None)]
        assert manager.wait_until_finished.call_count == (2 if batch_mode else 1)
        if scheduled:
            assert published[0] is not old_cache
            assert cache_allocations == ([] if external_actor else [expected_updates])
            if external_actor:
                assert published[0].version == expected_updates and published[0]._infer_cache is None
            assert schedule.completed == expected_updates
        else:
            assert published[0] is old_cache
            assert not cache_allocations
        assert scope["_update_error"][0] is None
    finally:
        stopped.set()
        with condition:
            condition.notify_all()
        thread.join(2)
    assert not thread.is_alive()
    with pytest.raises(RuntimeError, match="closed"):
        checkpoints.save(401, timeout=0.01)


def _pending(checkpoints):
    with checkpoints.condition:
        assert checkpoints.condition.wait_for(lambda: checkpoints.pending is not None, timeout=2)


def test_failed_save_reaches_caller_and_does_not_acknowledge_success():
    checkpoints = CheckpointRequests(threading.Condition())
    errors = []

    def request():
        try:
            checkpoints.save(400, timeout=2)
        except RuntimeError as error:
            errors.append(error)

    thread = threading.Thread(target=request)
    thread.start()
    _pending(checkpoints)
    checkpoints.service(Mock(side_effect=OSError("disk full")))
    thread.join(2)
    assert len(errors) == 1 and isinstance(errors[0].__cause__, OSError)


def test_timeout_is_cancelled_and_late_completion_cannot_release_next_request():
    checkpoints = CheckpointRequests(threading.Condition())
    with pytest.raises(TimeoutError):
        checkpoints.save(1, timeout=0)
    save = Mock()
    checkpoints.service(save)
    save.assert_not_called()
    started, finish = threading.Event(), threading.Event()

    def slow_save(step):
        started.set()
        assert finish.wait(2)

    def worker():
        _pending(checkpoints)
        checkpoints.service(slow_save)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        with pytest.raises(TimeoutError):
            checkpoints.save(2, timeout=0.1)
        assert started.is_set()
        with pytest.raises(RuntimeError, match="outstanding"):
            checkpoints.save(3, timeout=0.1)
    finally:
        finish.set()
        thread.join(2)
    with pytest.raises(TimeoutError):
        checkpoints.save(3, timeout=0.01)


def test_stop_wakes_checkpoint_caller():
    checkpoints = CheckpointRequests(threading.Condition())
    errors = []

    def request():
        try:
            checkpoints.save(400, timeout=2)
        except RuntimeError as error:
            errors.append(error)

    thread = threading.Thread(target=request)
    thread.start()
    _pending(checkpoints)
    checkpoints.close()
    thread.join(2)
    assert len(errors) == 1 and "stopped" in str(errors[0].__cause__)

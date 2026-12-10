from functools import partial
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from expo_ft.utils.learner_timing import LearnerTiming


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_compile_is_separate_cached_and_execution_is_ready(tmp_path):
    @partial(jax.jit, static_argnums=(1,))
    def update(x, utd):
        return jax.lax.fori_loop(0, utd, lambda _, a: a * 1.5 + 2, x)

    path = tmp_path / "timing.jsonl"
    timing = LearnerTiming(path)
    for _ in range(2):
        result = timing.run_jit("critic", update, jnp.ones(4), 3,
                                static_argnums=(1,), update=1)
        np.testing.assert_allclose(result, np.full(4, 12.875))
    timing.run_jit("critic", update, jnp.ones(4), 4, static_argnums=(1,), update=2)
    events = rows(path)
    assert sum(r["event"] == "end" and r["stage"] == "critic.compile" for r in events) == 2
    assert sum(r["event"] == "end" and r["stage"] == "critic.execute" for r in events) == 3
    assert all(r["seconds"] >= 0 for r in events if r["event"] == "end")


def test_begin_is_visible_before_completion_and_failure_is_persisted(tmp_path):
    path = tmp_path / "timing.jsonl"
    timing = LearnerTiming(path)
    with pytest.raises(RuntimeError):
        with timing.span("vla.execute", update=4):
            assert rows(path)[-1]["event"] == "begin"
            raise RuntimeError("device failure")
    assert rows(path)[-1]["event"] == "error"
    assert rows(path)[-1]["update"] == 4
    assert rows(path)[-1]["error_type"] == "RuntimeError"


def test_aot_lowering_accepts_openpi_typed_train_state_placeholders(tmp_path):
    import dataclasses
    import flax.nnx as nnx
    import optax
    from openpi.training.utils import TrainState

    class Model(nnx.Module):
        def __init__(self):
            self.weight = nnx.Param(jnp.ones(2))

    graph, params = nnx.split(Model())
    state = TrainState(step=jnp.asarray(0), params=params, model_def=graph,
                       opt_state=(), tx=optax.identity(), ema_decay=None, ema_params=None)

    @jax.jit
    def update(state):
        return dataclasses.replace(state, step=state.step + 1)

    result = LearnerTiming(tmp_path / "typed.jsonl").run_jit("vla", update, state)
    assert int(result.step) == 1

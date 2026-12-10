"""Synchronized learner phase timings persisted independently of episode logs."""

from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time

import jax
import openpi.shared.array_typing as at


class LearnerTiming:
    def __init__(self, path, *, mode="staged"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.lock = threading.Lock()
        self.executables = OrderedDict()

    def record(self, event, stage, **fields):
        row = dict(
            timestamp=datetime.now(timezone.utc).isoformat(),
            monotonic_s=time.monotonic(), event=event, stage=stage,
            execution_mode=self.mode, **fields,
        )
        # Opening and closing each line also flushes it on an interrupted run.
        # This file never waits for EpisodeSink to flush the whole episode.
        with self.lock, self.path.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        return row

    @contextmanager
    def span(self, stage, **fields):
        self.record("begin", stage, **fields)
        logging.info("Learner phase begin: %s %s", stage, fields)
        started = time.perf_counter()
        try:
            yield
        except BaseException as error:
            self.record("error", stage, seconds=time.perf_counter() - started,
                        error_type=type(error).__name__, error=str(error), **fields)
            raise
        else:
            seconds = time.perf_counter() - started
            self.record("end", stage, seconds=seconds, **fields)
            logging.info("Learner phase end: %s %.3fs %s", stage, seconds, fields)

    def run_jit(self, stage, function, *args, static_argnums=(), **fields):
        dynamic_args = tuple(a for i, a in enumerate(args) if i not in static_argnums)
        leaves, tree = jax.tree_util.tree_flatten(dynamic_args)
        signature = tuple(
            (tuple(jax.core.get_aval(x).shape), str(jax.core.get_aval(x).dtype),
             bool(getattr(jax.core.get_aval(x), "weak_type", False)),
             str(getattr(x, "sharding", None))) for x in leaves
        )
        key = (function, tree, signature, tuple(args[i] for i in static_argnums))
        executable = self.executables.get(key)
        if executable is None:
            with self.span(stage + ".compile", **fields):
                # AOT lowering reconstructs typed dataclasses with JAX ArgInfo
                # leaves. They are valid staging placeholders, not runtime
                # arrays accepted by jaxtyping's TrainState constructor.
                with at.disable_typechecking():
                    executable = function.lower(*args).compile()
            self.executables[key] = executable
            # Bound the cache when shapes or weak types change on warmup/resume.
            if len(self.executables) > 12:
                self.executables.popitem(last=False)
        else:
            self.executables.move_to_end(key)
        with self.span(stage + ".execute", **fields):
            with at.disable_typechecking():
                result = executable(*dynamic_args)
            jax.block_until_ready(result)
        return result

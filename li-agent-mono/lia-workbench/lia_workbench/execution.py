"""Run an experiment(config) context manager in an isolated process."""

import hashlib
from contextvars import ContextVar
import importlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
import threading
import time
import traceback

from ._live import atomic_json, is_alive, process_identity

_TERMINAL = {"finished", "failed", "cancelled", "lost"}
_stop_signal = ContextVar("workbench_stop", default=None)


def cancelled():
    """Check the current experiment's cooperative stop signal."""
    signal = _stop_signal.get()
    return signal is not None and signal.is_set()


class _Prepared:
    def __init__(self, manager, status):
        self.manager, self.status = manager, status

    def __enter__(self):
        return self.manager.__enter__()

    def __exit__(self, *error):
        result = self.manager.__exit__(*error)
        self.status["cleanup_complete"] = True
        return result


def _factory(source, directory):
    if source.endswith(".py"):
        path = Path(source).resolve()
        content = path.read_bytes()
        (directory / "experiment.py").write_bytes(content)
        sys.path.insert(0, str(path.parent))
        name = "_workbench_experiment_" + hashlib.sha256(content).hexdigest()[:16]
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        exec(compile(content, str(path), "exec"), module.__dict__)
    else:
        name = source if "." in source else f"lia_workbench.experiments.{source}"
        module = importlib.import_module(name)
    factory = getattr(module, "experiment", None)
    if not callable(factory):
        raise ValueError("experiment module must export experiment(config)")
    return factory


def _worker(
    root,
    source,
    config,
    project,
    name,
    start,
    stop,
    connection,
    owner,
    stop_timeout,
    review,
):
    from . import init

    cancellation = _stop_signal.set(stop)
    run = None
    status = {
        "phase": "preparing",
        "run_id": None,
        "cleanup_complete": False,
        "process": process_identity(),
        "experiment": source,
        "error": None,
    }
    finished = threading.Event()

    def watch_owner():
        while not finished.wait(0.1):
            if owner is not None and not is_alive(owner):
                stop.set()
                if not finished.wait(stop_timeout):
                    try:
                        if run is not None:
                            atomic_json(
                                run.dir / "execution.json",
                                {
                                    **status,
                                    "phase": "lost",
                                    "cleanup_complete": False,
                                    "error": "controller lost; cleanup timed out",
                                },
                            )
                    finally:
                        os._exit(70)
                return

    threading.Thread(target=watch_owner, name="owner-watch", daemon=True).start()

    def report(phase, **values):
        status.update(phase=phase, updated_at_ns=time.time_ns(), **values)
        if run is not None:
            atomic_json(run.dir / "execution.json", status)
        try:
            connection.send(dict(status))
        except (BrokenPipeError, EOFError, OSError):
            stop.set()

    try:
        run = init(
            project=project,
            name=name,
            config=config,
            dir=root,
            metadata={"source": "workbench", "experiment": source},
            review=False,
        )
        status["run_id"] = run.id
        report("preparing")
        factory = _factory(source, run.dir)
        entered = False
        try:
            with _Prepared(factory(config), status) as records:
                entered = True
                report("ready")
                while not start.wait(0.05):
                    if stop.is_set():
                        break
                if not stop.is_set():
                    report("running")
                    iterator = iter(records)
                    while not stop.is_set():
                        try:
                            data = next(iterator)
                        except StopIteration:
                            break
                        run.log(data)
                report("stopping")
        finally:
            status["entered"] = entered
        status["cleanup_complete"] = True
        cancelled = stop.is_set()
        run.finish(exit_code=130 if cancelled else 0)
        report("cancelled" if cancelled else "finished")
    except BaseException as error:
        detail = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
        if run is not None:
            try:
                run.log({"event": "execution_error", "error": detail})
            except Exception:
                pass
            try:
                run.finish(exit_code=1)
            except Exception as record_error:
                detail += f"\nRecording close failed: {record_error}"
        report("failed", error=detail)
    finally:
        finished.set()
        if run is not None and review is not None:
            run.start_review(**review)
        connection.close()
        _stop_signal.reset(cancellation)


class Execution:
    """Setup/start/stop one experiment repeatedly; each setup owns a fresh Run."""

    def __init__(
        self,
        root,
        experiment,
        *,
        config=None,
        project="experiments",
        name=None,
        stop_timeout=5,
        review=True,
    ):
        from .review import review_options

        self.review = review_options(review)
        if not isinstance(experiment, str) or not experiment:
            raise ValueError("experiment must be a module name or Python file")
        if not 0 < stop_timeout <= 60:
            raise ValueError("stop_timeout must be between 0 and 60 seconds")
        self.root = Path(root).expanduser().resolve()
        self.experiment = (
            str(Path(experiment).resolve())
            if experiment.endswith(".py")
            else experiment
        )
        self.config = json.loads(
            json.dumps({} if config is None else config, allow_nan=False)
        )
        if not isinstance(self.config, dict):
            raise ValueError("config must be a JSON object")
        self.project, self.name, self.stop_timeout = (
            project,
            name or Path(experiment).stem,
            stop_timeout,
        )
        self._context = multiprocessing.get_context("spawn")
        self._lock = threading.RLock()
        self._process, self._connection, self._stop_at = None, None, None
        self._status = {"phase": "idle", "run_id": None, "cleanup_complete": False}

    def setup(self, *, config=None):
        with self._lock:
            status = self.status()
            if status["phase"] not in _TERMINAL | {"idle"}:
                raise RuntimeError("an execution is already active")
            selected = self.config if config is None else config
            selected = json.loads(json.dumps(selected, allow_nan=False))
            if not isinstance(selected, dict):
                raise ValueError("config must be a JSON object")
            if self._process is not None:
                if status["phase"] not in _TERMINAL:
                    raise RuntimeError("an execution is already active")
                self._process.join(timeout=1)
                if self._process.is_alive():
                    raise RuntimeError("previous execution is still exiting")
                self._connection.close()
                self._process.close()
            self.config = selected
            self._start, self._stop = self._context.Event(), self._context.Event()
            self._connection, sender = self._context.Pipe(duplex=False)
            self._process = self._context.Process(
                target=_worker,
                args=(
                    str(self.root),
                    self.experiment,
                    self.config,
                    self.project,
                    self.name,
                    self._start,
                    self._stop,
                    sender,
                    process_identity(),
                    self.stop_timeout,
                    self.review,
                ),
                daemon=True,
            )
            self._status = {
                "phase": "preparing",
                "run_id": None,
                "cleanup_complete": False,
            }
            self._stop_at = None
            self._process.start()
            sender.close()
            self._monitor = threading.Thread(
                target=self._watch,
                args=(self._process,),
                name="execution-watch",
                daemon=True,
            )
            self._monitor.start()
            return dict(self._status)

    def _watch(self, process):
        while True:
            with self._lock:
                if self._process is not process:
                    return
                self.status()
                if not self._process.is_alive():
                    return
            time.sleep(0.05)

    def _drain(self):
        if self._connection is not None:
            while self._connection.poll():
                try:
                    self._status = self._connection.recv()
                except EOFError:
                    break

    def _lost(self, message):
        self._status.update(
            phase="lost",
            cleanup_complete=False,
            error=message,
            updated_at_ns=time.time_ns(),
        )
        if self._status.get("run_id"):
            from .history import History

            directory = History(self.root)._directory(self._status["run_id"])
            atomic_json(directory / "execution.json", self._status)

    def status(self):
        with self._lock:
            self._drain()
            if self._process is not None:
                if (
                    self._stop_at is not None
                    and self._process.is_alive()
                    and time.monotonic() - self._stop_at > self.stop_timeout
                ):
                    self._process.kill()
                    self._process.join(timeout=1)
                    self._lost(
                        "execution did not stop in time; resource cleanup and physical stop are unconfirmed"
                    )
                    self._stop_at = None
                elif (
                    not self._process.is_alive()
                    and self._status["phase"] not in _TERMINAL
                ):
                    self._drain()
                    if self._status["phase"] not in _TERMINAL:
                        self._lost(
                            f"worker exited ({self._process.exitcode}); cleanup is unconfirmed"
                        )
            return dict(self._status)

    def start(self):
        with self._lock:
            if self.status()["phase"] != "ready":
                raise RuntimeError("execution must be ready before start")
            self._start.set()
            return dict(self._status)

    def stop(self):
        with self._lock:
            if self.status()["phase"] not in _TERMINAL | {"idle"}:
                self._stop.set()
                if self._stop_at is None:
                    self._stop_at = time.monotonic()
                self._status["phase"] = "stopping"
            return dict(self._status)

    def close(self):
        self.stop()
        deadline = time.monotonic() + self.stop_timeout + 2
        while (
            self._process is not None
            and self._process.is_alive()
            and time.monotonic() < deadline
        ):
            self.status()
            self._process.join(timeout=0.05)
        return self.status()

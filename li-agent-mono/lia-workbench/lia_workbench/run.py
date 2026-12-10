"""A process-local recording session with explicit and interpreter-exit finalization."""

import atexit
from collections.abc import Mapping
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import threading
import time
import uuid

from .record import Recorder
from copy import deepcopy
from ._live import atomic_json, present, process_identity


def _provenance():
    from importlib.metadata import PackageNotFoundError, version
    import subprocess

    versions = {}
    for package in (
        "lia-workbench",
        "inspect-robots",
        "lia-policies",
        "lia-robots",
        "lia-sim",
        "numpy",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    result = {"packages": versions}
    try:
        revision = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
            )
            .decode()
            .strip()
        )
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, timeout=2
        )
        result["git"] = {"revision": revision, "dirty": bool(dirty)}
    except (OSError, subprocess.SubprocessError):
        result["git"] = None
    return result


class Run:
    """Own an experiment's directory, configuration, steps and record writer."""

    def __init__(
        self,
        *,
        project,
        name,
        config,
        directory,
        metadata,
        max_pending_bytes,
        max_record_bytes,
        max_pending_records,
        close_timeout_s,
        review=True,
    ):
        from .review import review_options

        self._review = review_options(review)
        if not isinstance(project, str) or not project.strip():
            raise ValueError("project must be a nonempty string")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("name must be a nonempty string or None")
        config, metadata = (
            {} if config is None else config,
            {} if metadata is None else metadata,
        )
        if not isinstance(config, Mapping) or not isinstance(metadata, Mapping):
            raise TypeError("config and metadata must be mappings")
        self._id = uuid.uuid4().hex
        self._description = deepcopy(
            {
                "run": {
                    "id": self._id,
                    "project": project,
                    "name": name or self._id,
                    "config": config,
                    "created_at_ns": time.time_ns(),
                },
                "user": metadata,
                "provenance": _provenance(),
            }
        )
        root = Path(directory).expanduser().resolve()
        self._dir = root / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{self._id}"
        self._dir.mkdir(parents=True, exist_ok=False)
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self._last_step = -1
        self._state, self._error = "running", None
        self._completion = None
        try:
            self._recorder = Recorder(
                self.path,
                metadata=deepcopy(self._description),
                max_pending_bytes=max_pending_bytes,
                max_record_bytes=max_record_bytes,
                max_pending_records=max_pending_records,
                close_timeout_s=close_timeout_s,
                preview_dir=self._dir,
            )
        except BaseException:
            if not any(self._dir.iterdir()):
                self._dir.rmdir()
            raise
        self._manifest = {
            **present(deepcopy(self._description)["run"]),
            "state": "running",
            "metadata": present(metadata),
            "process": process_identity(),
        }
        self._save_manifest()

    def _save_manifest(self):
        try:
            atomic_json(self._dir / "run.json", self._manifest)
        except OSError as error:
            print(
                f"lia_workbench: run description unavailable: {error}", file=sys.stderr
            )

    @property
    def id(self):
        return self._id

    @property
    def dir(self):
        return self._dir

    @property
    def path(self):
        return self._dir / "records.rrd"

    @property
    def project(self):
        return deepcopy(self._description)["run"]["project"]

    @property
    def name(self):
        return deepcopy(self._description)["run"]["name"]

    @property
    def config(self):
        return deepcopy(self._description)["run"]["config"]

    @property
    def state(self):
        return self._state

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError(
                "a Run cannot be used from another process; call init() in that process"
            )

    def log(self, data, *, step=None, timestamp_ns=None, clock_id=None, metadata=None):
        self._check_process()
        if not self._lock.acquire(blocking=False):
            self._recorder._fail("concurrent Run recording submission")
        try:
            if self._state != "running":
                raise RuntimeError("this Run is finished")
            selected = self._last_step + 1 if step is None else step
            self._recorder.log(
                data,
                step=selected,
                timestamp_ns=timestamp_ns,
                clock_id=clock_id,
                metadata=metadata,
            )
            self._last_step = max(self._last_step, selected)
        finally:
            self._lock.release()

    def finish(self, exit_code=0):
        self._check_process()
        if exit_code is not None and type(exit_code) is not int:
            raise TypeError("exit_code must be an integer or None")
        with self._lock:
            if self._state != "running":
                if self._error is not None:
                    raise self._error
                return
            if self._completion is None:
                state = (
                    "closed"
                    if exit_code is None
                    else "finished"
                    if exit_code == 0
                    else "failed"
                )
                self._completion = {
                    "exit_code": exit_code,
                    "state": state,
                    "finished_at_ns": time.time_ns(),
                }
            try:
                self._recorder.close(metadata=self._completion)
                self._state = self._completion["state"]
            except Exception as error:
                self._state, self._error = "failed", error
                raise
            finally:
                if self._state != "running":
                    self._manifest.update(self._completion or {})
                    self._manifest["state"] = self._state
                    if self._error is not None:
                        self._manifest["error"] = str(self._error)
                    self._save_manifest()
                    _clear_run(self)
                    if self._review is not None:
                        self.start_review()

    def start_review(self, **options):
        from .review import start_review

        if self.state == "running":
            raise RuntimeError("finish the Run before generating its review")
        try:
            return start_review(
                self.dir,
                partial=not self.path.exists(),
                **{**(self._review or {}), **options},
            )
        except Exception as error:
            try:
                output = self.dir / "review"
                output.mkdir(exist_ok=True)
                atomic_json(
                    output / "status.json", {"state": "failed", "error": str(error)}
                )
            except OSError:
                print(f"lia_workbench: review unavailable: {error}", file=sys.stderr)


_lock = threading.RLock()
_current_run: Run | None = None


def init(
    *,
    project="default",
    name=None,
    config=None,
    dir=None,
    metadata=None,
    max_pending_bytes=64 * 1024**2,
    max_record_bytes=16 * 1024**2,
    max_pending_records=256,
    close_timeout_s=5.0,
    review=True,
) -> Run:
    global _current_run
    with _lock:
        if _current_run is not None:
            raise RuntimeError("a Run is already active; call finish() before init()")
        directory = (
            dir
            if dir is not None
            else Path(os.environ.get("LIA_HOME", "~/.lia")).expanduser() / "runs"
        )
        run = Run(
            project=project,
            name=name,
            config=config,
            directory=directory,
            metadata=metadata,
            max_pending_bytes=max_pending_bytes,
            max_record_bytes=max_record_bytes,
            max_pending_records=max_pending_records,
            close_timeout_s=close_timeout_s,
            review=review,
        )
        _current_run = run
        return run


def _get_run():
    with _lock:
        if _current_run is None:
            raise RuntimeError("no active Run; call lia_workbench.init() first")
        return _current_run


def _clear_run(run):
    global _current_run
    with _lock:
        if _current_run is run:
            _current_run = None


def log(data, *, step=None, timestamp_ns=None, clock_id=None, metadata=None):
    _get_run().log(
        data, step=step, timestamp_ns=timestamp_ns, clock_id=clock_id, metadata=metadata
    )


def finish(exit_code=0):
    with _lock:
        run = _current_run
    if run is not None:
        run.finish(exit_code)


def _finish_at_exit():
    try:
        finish(exit_code=None)
    except Exception as error:
        print(f"lia_workbench: recording finalization failed: {error}", file=sys.stderr)


def _after_fork():
    global _lock, _current_run
    _lock, _current_run = threading.RLock(), None


atexit.register(_finish_at_exit)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)

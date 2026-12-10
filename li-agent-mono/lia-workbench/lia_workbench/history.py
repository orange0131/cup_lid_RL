"""Discover local runs without requiring their producer or a running service."""

from collections import deque
from dataclasses import fields
from functools import lru_cache
from itertools import islice
from pathlib import Path
import re
import threading

from ._live import is_alive, present, read_json
from .record import read_metadata, read_records


class History:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self._metadata = lru_cache(maxsize=64)(
            lambda path, identity: read_metadata(path)
        )
        self._metadata_lock = threading.Lock()

    def _directory(self, run_id):
        if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise KeyError("unknown run")
        for directory in self.root.glob(f"run-*-{run_id}"):
            if directory.is_dir() and directory.resolve().parent == self.root:
                return directory
        raise KeyError("unknown run")

    def _item(self, directory):
        path = directory / "records.rrd"
        if not path.exists() and not path.with_name(path.name + ".partial").exists():
            return None
        try:
            manifest = self._json(directory, "run.json")
        except (OSError, ValueError):
            manifest = {}
        storage = "partial"
        if path.is_symlink():
            storage = "invalid"
        elif path.is_file():
            try:
                stat = path.stat()
                with self._metadata_lock:
                    description = self._metadata(
                        path,
                        (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
                    )
                finalization_failed = manifest.get(
                    "state"
                ) == "failed" and manifest.get("error")
                manifest = {
                    **manifest,
                    **present(description["metadata"]["run"]),
                    **description["completion"],
                    "metadata": present(description["metadata"].get("user", {})),
                }
                if finalization_failed:
                    manifest["state"] = "failed"
                storage = "complete"
            except Exception as error:
                storage = "invalid"
                manifest["error"] = str(error)
        if not manifest:
            return None
        state = manifest.get("state", "unknown")
        if state == "running" and not is_alive(manifest.get("process")):
            state = "unknown"
        item = {**manifest, "state": state, "storage": storage}
        try:
            item["execution"] = self._json(directory, "execution.json")
            if item["execution"].get("phase") not in (
                "finished",
                "failed",
                "cancelled",
                "lost",
            ) and not is_alive(item["execution"].get("process")):
                item["execution"] = {
                    **item["execution"],
                    "phase": "lost",
                    "cleanup_complete": False,
                }
        except (OSError, ValueError):
            pass
        return item

    @staticmethod
    def _json(directory, name):
        path = directory / name
        if path.is_symlink():
            raise ValueError("run files cannot be symlinks")
        value = read_json(path)
        if not isinstance(value, dict):
            raise ValueError("run snapshots must be objects")
        return value

    def list(self, *, project=None, state=None, search="", offset=0, limit=50):
        self._page(offset, limit)
        items = []
        for directory in self.root.glob("run-*"):
            if not directory.is_dir() or directory.resolve().parent != self.root:
                continue
            item = self._item(directory)
            if (
                item is None
                or (project and item.get("project") != project)
                or (state and item.get("state") != state)
            ):
                continue
            if (
                search.casefold()
                not in f"{item.get('name', '')} {item.get('project', '')} {item.get('id', '')}".casefold()
            ):
                continue
            items.append(item)
        items.sort(key=lambda item: item.get("created_at_ns", 0), reverse=True)
        return {"items": items[offset : offset + limit], "total": len(items)}

    def get(self, run_id):
        directory = self._directory(run_id)
        item = self._item(directory)
        if item is None:
            raise KeyError("unknown run")
        return item

    def file(self, run_id):
        directory = self._directory(run_id)
        if self.get(run_id)["storage"] != "complete":
            raise ValueError("recording is not complete")
        path = directory / "records.rrd"
        if path.resolve().parent != directory.resolve():
            raise ValueError("recording must be inside its run directory")
        return path

    def review(self, run_id):
        directory = self._directory(run_id)
        if (directory / "review").is_symlink():
            raise ValueError("review directory cannot be a symlink")
        result = {}
        for name in ("summary", "status"):
            try:
                result[name] = self._json(directory / "review", name + ".json")
            except FileNotFoundError:
                result[name] = None
        status = result["status"]
        if (
            status
            and status.get("state") in ("pending", "running")
            and not is_alive(status.get("process"))
        ):
            result["status"] = {
                **status,
                "state": "failed",
                "error": "review process exited before completion",
            }
        return result

    def events(self, run_id, **options):
        from .review import read_events

        directory = self._directory(run_id)
        self.artifact(run_id, "events.jsonl")
        return read_events(directory, **options)

    def visualization(self, run_id):
        from .visualization import status

        directory = self._directory(run_id)
        try:
            self._json(directory, "visualization.json")
            result = status(directory)
        except (OSError, ValueError):
            result = {"state": "unavailable", "complete_history": False}
        return {**result, "timeline": "sequence"}

    def artifact(self, run_id, name):
        directory = self._directory(run_id) / "review"
        if directory.is_symlink():
            raise ValueError("review directory cannot be a symlink")
        summary = self._json(directory, "summary.json")
        allowed = {"summary.json", "events.jsonl"}
        for artifact in summary.get("artifacts", []):
            allowed.add(artifact["path"])
            if artifact.get("timeline"):
                allowed.add(artifact["timeline"])
        path = directory / name
        if (
            name not in allowed
            or not path.resolve().is_relative_to(directory.resolve())
            or path.is_symlink()
        ):
            raise KeyError("unknown artifact")
        return path

    @staticmethod
    def _page(offset, limit):
        if (
            type(offset) is not int
            or offset < 0
            or type(limit) is not int
            or not 1 <= limit <= 100
        ):
            raise ValueError("offset must be nonnegative and limit between 1 and 100")

    def records(self, run_id, *, offset=0, limit=10):
        self._page(offset, limit)
        with_records = read_records(self.file(run_id))
        try:
            values = list(islice(with_records, offset, offset + limit + 1))
            return {
                "items": [
                    present({f.name: getattr(r, f.name) for f in fields(r)})
                    for r in values[:limit]
                ],
                "offset": offset,
                "has_more": len(values) > limit,
            }
        finally:
            with_records.close()

    def series(self, run_id, *, field, limit=500):
        if not isinstance(field, str) or not field or not 1 <= limit <= 2000:
            raise ValueError("field and a limit between 1 and 2000 are required")
        import json

        directory = self._directory(run_id)
        index = directory / "review" / "events.jsonl"
        points = deque(maxlen=limit)
        import math

        summary = self.review(run_id).get("summary") if index.is_file() else None
        if index.is_file():
            self.artifact(run_id, "events.jsonl")
        stride = max(
            1,
            math.ceil(
                (summary or {}).get("counts", {}).get("records", 0) / max(1, limit - 1)
            ),
        )
        matched, last = 0, None

        def values():
            if index.is_file():
                with index.open() as stream:
                    yield from (json.loads(line) for line in stream)
            else:
                for record in read_records(self.file(run_id)):
                    yield {
                        "data": record.data,
                        "sequence": record.sequence,
                        "step": record.step,
                    }

        for record in values():
            value = record["data"]
            for key in field.split("/"):
                if isinstance(value, dict):
                    value = value.get(key)
                elif (
                    isinstance(value, (list, tuple))
                    and key.isdigit()
                    and int(key) < len(value)
                ):
                    value = value[int(key)]
                else:
                    value = None
            if type(value) in (int, float):
                last = {
                    "sequence": record["sequence"],
                    "step": record["step"],
                    "value": present(value),
                }
                if matched % stride == 0:
                    points.append(last)
                matched += 1
        if last is not None and (not points or points[-1] != last):
            points.append(last)
        return {"field": field, "points": list(points)}

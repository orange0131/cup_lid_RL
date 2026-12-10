"""Native Rerun records shared by the viewer, review and data readers."""

from dataclasses import fields
from collections.abc import Mapping
from pathlib import Path
import time
from urllib.parse import quote

import numpy as np
import pyarrow as pa
import rerun as rr
from rerun.chunk import RrdReader

from .recorder import RecordingError
from .types import Record

_COMPONENTS = ["Tensor:data", "Image:buffer", "DepthImage:buffer"]
_FIELD_TYPES = {
    "dict": pa.list_(pa.string()),
    "list": pa.uint64(),
    "tuple": pa.uint64(),
    "none": pa.null(),
    "str": pa.string(),
    "bool": pa.bool_(),
    "int": pa.int64(),
    "uint": pa.uint64(),
    "float": pa.float64(),
    "bytes": pa.binary(),
}


def _child(path, key):
    return path + "/" + rr.escape_entity_path_part(quote(str(key), safe="-_.") or "%_")


def _log_fields(recording, root, value, *, static=False, samples=None, epoch=None):
    columns, size = {}, 0
    samples = samples or {}

    def visit(path, value):
        nonlocal size
        if isinstance(value, np.generic):
            value = value.item()
        relative = path[len(root) :].lstrip("/")
        if isinstance(value, np.ndarray):
            size += value.nbytes
            attributes = {
                "lia.kind": ["array"],
                "lia.dtype": [value.dtype.str],
                "lia.shape": pa.array([list(value.shape)], type=pa.list_(pa.uint64())),
            }
            components = []
            if path in samples:
                attributes["lia.path"] = [path]
                path, sequence = samples[path]
                attributes["lia.image_sequence"] = pa.array([sequence], type=pa.int64())
            else:
                native = value.astype(
                    np.uint8
                    if value.dtype.kind == "b"
                    else value.dtype.newbyteorder("="),
                    copy=False,
                )
                components.append(rr.Tensor(native))
            recording.log(
                path,
                *components,
                rr.AnyValues(**attributes),
                static=static,
                strict=True,
            )
            return
        if isinstance(value, dict):
            kind, scalar = "dict", list(value)
        elif isinstance(value, (list, tuple)):
            kind = "tuple" if isinstance(value, tuple) else "list"
            scalar = len(value)
        elif value is None:
            kind, scalar = "none", None
        else:
            kind, scalar = type(value).__name__, value
            if kind == "int" and value > 2**63 - 1:
                kind = "uint"
        columns.setdefault(kind, []).append({"path": relative, "value": scalar})
        if kind == "dict":
            for key, child in value.items():
                visit(_child(path, key), child)
        elif kind in ("list", "tuple"):
            for key, child in enumerate(value):
                visit(_child(path, key), child)

    visit(root, value)
    if columns:
        arrays = {
            "lia.fields." + kind: pa.array(
                values,
                type=pa.struct([("path", pa.string()), ("value", _FIELD_TYPES[kind])]),
            )
            for kind, values in columns.items()
        }
        if epoch is not None:
            arrays["lia.epoch"] = pa.array([epoch], type=pa.int64())
        size += sum(array.nbytes for array in arrays.values())
        recording.log(root, rr.AnyValues(**arrays), static=static, strict=True)
    return size


def _value(entries, path):
    entry = entries[path]
    kind = entry["lia.kind"][0].as_py()
    if kind == "dict":
        return {
            key: _value(entries, _child(path, key))
            for key in entry["lia.keys"][0].as_py()
        }
    if kind in ("list", "tuple"):
        values = [
            _value(entries, _child(path, i))
            for i in range(entry["lia.length"][0].as_py())
        ]
        return tuple(values) if kind == "tuple" else values
    if kind == "none":
        return None
    if kind == "str":
        return entry["TextDocument:text"][0].as_py()
    if kind == "array":
        if "_image" in entry:
            return entry["_image"].copy()
        dtype = np.dtype(entry["lia.dtype"][0].as_py())
        shape = entry["lia.shape"][0].as_py()
        if "Tensor:data" in entry:
            values = entry["Tensor:data"][0]["buffer"].value.values.to_numpy(
                zero_copy_only=False
            )
        else:
            buffer = entry.get("Image:buffer", entry.get("DepthImage:buffer"))
            values = (
                buffer[0]
                .values.to_numpy(zero_copy_only=False)
                .view(dtype.newbyteorder("="))
            )
        return values.astype(dtype, copy=False).reshape(shape).copy()
    return entry["lia." + kind][0].as_py()


def _entries(chunks):
    entries = {}
    for entity, row in chunks:
        entry = entries.setdefault(entity, {})
        for name, value in row.items():
            if name.startswith("lia.fields."):
                kind = name[len("lia.fields.") :]
                for i, relative in enumerate(value.field("path").to_pylist()):
                    target = entries.setdefault(
                        entity + ("/" + relative if relative else ""), {}
                    )
                    target["lia.kind"] = pa.array([kind])
                    field = {
                        "dict": "lia.keys",
                        "list": "lia.length",
                        "tuple": "lia.length",
                        "str": "TextDocument:text",
                    }.get(kind, "lia." + kind)
                    target[field] = value.field("value").slice(i, 1)
            else:
                entry[name] = value
    for entity, row in list(entries.items()):
        if "lia.path" in row:
            entries[row["lia.path"][0].as_py()] = row
    return entries


def _resolve_images(entries, frames, sequence):
    epoch = entries["/lia/records"]["lia.epoch"][0].as_py()
    for entity, entry in list(entries.items()):
        if "lia.path" not in entry or not entity.startswith("/epochs/"):
            continue
        path = entry["lia.path"][0].as_py()
        relative = path.removeprefix("/lia/records/data/").removeprefix("observation/")
        section, _, name = relative.partition("/")
        group = {"images": "cameras", "state": "state"}.get(section)
        key = (section, name)
        if group is None or entity != f"/epochs/{epoch}/{group}/{name}":
            raise RecordingError(
                f"invalid image entity at sequence {sequence}: {entity}"
            )
        target = entry["lia.image_sequence"][0].as_py()
        if target == sequence and (
            "Image:buffer" in entry or "DepthImage:buffer" in entry
        ):
            frames[key] = (entity, target, _value(entries, path))
        elif key not in frames or frames[key][:2] != (entity, target):
            raise RecordingError(
                f"missing image reference at sequence {sequence}: {entity}@{target}"
            )
        pixels = frames[key][2]
        if (
            pixels.dtype.str != entry["lia.dtype"][0].as_py()
            or list(pixels.shape) != entry["lia.shape"][0].as_py()
        ):
            raise RecordingError(
                f"image reference metadata differs at sequence {sequence}"
            )
        entry["_image"] = pixels


def _rows(stream):
    for chunk in stream:
        batch = chunk.to_record_batch()
        names = [
            name
            for name in batch.schema.names
            if name.startswith("lia.") or name in _COMPONENTS
        ]
        if not names:
            continue
        for i in range(batch.num_rows):
            sequence = (
                batch.column("sequence")[i].as_py()
                if "sequence" in batch.schema.names
                else None
            )
            yield (
                sequence,
                str(chunk.entity_path),
                {
                    name: batch.column(name)[i].values
                    for name in names
                    if batch.column(name)[i].is_valid
                },
            )


def _static(store, path):
    chunks = store.stream().filter(content=path + "/**", is_static=True)
    return _value(_entries((entity, row) for _, entity, row in _rows(chunks)), path)


class Writer:
    def __init__(self, path, metadata):
        from ..integrations.rerun import RecordMapper
        from ..review import json_value
        import json

        self.recording = rr.RecordingStream(
            "lia-workbench",
            recording_id=metadata.get("run", {}).get("id"),
            batcher_config=rr.ChunkBatcherConfig(
                flush_tick=2.0, flush_num_bytes=128 * 1024**2
            ),
        )
        self.recording.save(path)
        self.mapper = RecordMapper(self.recording, live=False)
        self.recording.log(
            "/run",
            rr.TextDocument(json.dumps(json_value(metadata), ensure_ascii=False)),
            static=True,
        )
        _log_fields(
            self.recording,
            "/lia/description",
            {"format_version": 1, "metadata": metadata},
            static=True,
        )
        self.count = self.flushed = self._pending_bytes = 0
        self.last_flush = time.monotonic()

    def write(self, record):
        entities = self.mapper.log(record)
        self.mapper._time(record)
        root = "/lia/records/data" + (
            "/observation"
            if isinstance(record.data.get("observation"), Mapping)
            else ""
        )
        samples = {
            _child(_child(root, section), name): entity
            for (section, name), entity in entities.items()
        }
        self._pending_bytes += _log_fields(
            self.recording,
            "/lia/records",
            {f.name: getattr(record, f.name) for f in fields(Record)},
            samples=samples,
            epoch=self.mapper.epoch,
        )
        self.count += 1
        if (
            self._pending_bytes >= 128 * 1024**2
            or self.count - self.flushed >= 1024
            or time.monotonic() - self.last_flush >= 2.0
        ):
            self.flush()

    def flush(self):
        if self.count == self.flushed:
            return
        self.recording.flush(timeout_sec=2)
        self.recording.reset_time()
        self.recording.set_time("sequence", sequence=self.count - 1)
        self.recording.log(
            "/lia/batch",
            rr.AnyValues(**{"lia.batch_end": pa.array([self.count], type=pa.uint64())}),
            strict=True,
        )
        self.recording.flush(timeout_sec=2)
        self.flushed, self._pending_bytes = self.count, 0
        self.last_flush = time.monotonic()

    def close(self, metadata, failed):
        self.flush()
        self.mapper.finish()
        _log_fields(
            self.recording,
            "/lia/completion",
            {
                "status": "incomplete" if failed else "complete",
                "written": self.count,
                "metadata": metadata,
            },
            static=True,
        )
        self.recording.flush(timeout_sec=2)
        self.recording.disconnect()


def _open(path, *, partial=False):
    path = Path(path)
    if not partial and path.name.endswith(".partial"):
        raise RecordingError("recording was not finalized successfully")
    try:
        store = RrdReader(path).store()
        description = _static(store, "/lia/description")
        completion = _static(store, "/lia/completion")
        if description.get("format_version") != 1:
            raise RecordingError("unsupported recording version")
        if not partial and completion.get("status") != "complete":
            raise RecordingError("recording was not finalized successfully")
        if type(completion.get("written")) is not int or completion["written"] < 0:
            raise RecordingError("invalid recording count")
        return store, description, completion
    except (RuntimeError, ValueError, KeyError) as error:
        if isinstance(error, RecordingError):
            raise
        raise RecordingError(str(error)) from error


def read_metadata(path):
    _, description, completion = _open(path)
    return {**description, "completion": completion["metadata"]}


def _records(store, expected):
    count, pending, frames = 0, {}, {}
    try:
        stream = store.stream().filter(has_timeline="sequence", is_static=False)
        for sequence, entity, row in _rows(stream):
            if "lia.batch_end" not in row:
                pending.setdefault(sequence, []).append((entity, row))
                continue
            through = row["lia.batch_end"][0].as_py()
            while count < through:
                if count not in pending:
                    raise RecordingError(
                        f"expected {expected} records, missing sequence {count}"
                    )
                entries = _entries(pending.pop(count))
                _resolve_images(entries, frames, count)
                record = Record(**_value(entries, "/lia/records"))
                if record.sequence != count:
                    raise RecordingError("record sequence is incomplete")
                count += 1
                yield record
    except (RuntimeError, ValueError, KeyError, TypeError) as error:
        if isinstance(error, RecordingError):
            raise
        raise RecordingError(f"invalid record fields: {error}") from error
    if count != expected or pending:
        raise RecordingError(f"expected {expected} records, found {count}")


def read_records(path):
    store, _, completion = _open(path)
    yield from _records(store, completion["written"])


def read_diagnostic_records(path, status):
    status.update(state="partial", validated_records=0, error=None)
    try:
        store, _, completion = _open(path, partial=True)
        for record in _records(store, completion["written"]):
            status["validated_records"] += 1
            yield record
        if completion["status"] == "complete" and not str(path).endswith(".partial"):
            status["state"] = "complete"
        else:
            status["error"] = "recording was not finalized successfully"
    except (OSError, RecordingError) as error:
        status["error"] = str(error)

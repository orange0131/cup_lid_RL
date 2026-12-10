"""Generic event projection; external facts never invoke robot controls."""

from collections import deque
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import threading
import time
import uuid

from ..redaction import redact


class EventConflict(ValueError):
    pass


class Monitor:
    def __init__(self, recorder_factory, *, capacity=2048, recovered=()):
        self.epoch = uuid.uuid4().hex
        self._factory = recorder_factory
        self._events = deque(maxlen=capacity)
        self._lock = threading.RLock()
        self._ingest_lock = threading.Lock()
        self._cursor = 0
        self._dedup = {}
        self._sources = {}
        self._recorders = {}
        self._recordings = {}
        self._closing = False
        self._dropped = 0
        self._drop_after_cursor = 0
        for event in recovered:
            if event.get("source") != "lia":
                envelope = {
                    key: value
                    for key, value in event.items()
                    if key
                    not in (
                        "principal",
                        "received_at",
                        "recording_id",
                        "cursor",
                        "content_digest",
                    )
                }
                scope = {
                    key: envelope[key]
                    for key in ("source", "source_instance_id", "source_session_id")
                }
                identity, digest = self._validate(envelope, [scope])
                self._dedup[identity] = event.get("content_digest", digest)
                if len(self._dedup) > 100000:
                    raise RuntimeError(
                        "recovered event identity capacity exhausted; use another recording root"
                    )
                self._project_external(event)
            self._append(event)

    def _project_external(self, event):
        source_key = tuple(
            event[key] for key in ("source", "source_instance_id", "source_session_id")
        )
        source = self._sources.setdefault(
            source_key,
            dict(
                source=source_key[0],
                source_instance_id=source_key[1],
                source_session_id=source_key[2],
                principal=event["principal"],
                status="unknown",
                source_sequence=None,
                field_sequences={},
            ),
        )
        source["last_received_at"] = event["received_at"]
        if event.get("recording_id"):
            self._recordings.setdefault(event["principal"], set()).add(
                event["recording_id"]
            )
        sequence = event.get("source_sequence")
        source["ordering_unknown"] = sequence is None
        if event["type"] in ("task.status", "task.progress", "task.result"):
            field = event["type"].split(".")[1]
            previous = source["field_sequences"].get(field)
            if sequence is not None and previous is not None and sequence < previous:
                return
            if sequence is not None:
                source["source_sequence"] = max(
                    sequence, source["source_sequence"] or 0
                )
                source["field_sequences"][field] = sequence
            if event["type"] != "task.status" or "status" in event["data"]:
                source[field] = deepcopy(
                    event["data"].get("status") if field == "status" else event["data"]
                )

    def _append(self, value):
        self._cursor += 1
        event = {
            **deepcopy(value),
            "cursor": self._cursor,
            "received_at": value.get("received_at", time.time()),
        }
        self._events.append(event)
        return event

    def native(self, event):
        if not self._lock.acquire(blocking=False):
            self._dropped += 1
            self._drop_after_cursor = self._cursor
            return None
        try:
            return self._append(
                dict(
                    source="lia",
                    principal=event.get("principal"),
                    type=event["event"],
                    correlation={
                        key: event.get(key) or event.get("result", {}).get(key)
                        for key in (
                            "call_id",
                            "session_id",
                            "operation_id",
                            "recording_id",
                        )
                    },
                    data=event,
                    received_at=event.get("received_at", time.time()),
                )
            )
        finally:
            self._lock.release()

    def _validate(self, event, scopes):
        if (
            not isinstance(event, dict)
            or type(event.get("schema_version")) is not int
            or event["schema_version"] != 1
        ):
            raise ValueError("unsupported event schema_version")
        keys = (
            "source",
            "source_instance_id",
            "source_session_id",
            "source_event_id",
            "type",
        )
        if any(
            not isinstance(event.get(key), str) or not 0 < len(event[key]) <= 256
            for key in keys
        ):
            raise ValueError("event identity and type must be nonempty bounded strings")
        if event["source"] == "lia" or not any(
            all(scope.get(key) in ("*", event[key]) for key in keys[:3])
            for scope in scopes
        ):
            raise PermissionError(
                "event source or session is outside authenticated scope"
            )
        allowed = set(keys) | {
            "schema_version",
            "timestamp",
            "source_sequence",
            "correlation",
            "data",
            "extensions",
        }
        if set(event) - allowed or "timestamp" not in event:
            raise ValueError("unknown envelope fields or missing timestamp")
        if event["timestamp"] is not None:
            if not isinstance(event["timestamp"], str):
                raise ValueError("timestamp must be ISO time or null")
            datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
        if "source_sequence" in event and (
            type(event["source_sequence"]) is not int or event["source_sequence"] < 0
        ):
            raise ValueError("source_sequence must be a nonnegative integer")
        if not isinstance(event.get("data"), dict) or not isinstance(
            event.get("correlation"), dict
        ):
            raise ValueError("data and correlation must be objects")
        if any(
            not isinstance(value, str) or len(value) > 256
            for value in event["correlation"].values()
            if value is not None
        ):
            raise ValueError("correlation identities must be bounded strings or null")
        extensions = event.get("extensions", {})
        if not isinstance(extensions, dict) or set(extensions) - {event["source"]}:
            raise ValueError("extensions must be namespaced by source")
        encoded = json.dumps(
            event, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        if len(encoded.encode()) > 65536:
            raise ValueError("event exceeds 64 KiB")
        identity = tuple(event[key] for key in keys[:4])
        return identity, hashlib.sha256(encoded.encode()).hexdigest()

    def ingest(self, events, principal, scopes):
        if not isinstance(events, list) or not 1 <= len(events) <= 64:
            raise ValueError("batch must contain 1..64 events")
        if len(json.dumps(events, allow_nan=False).encode()) > 256 * 1024:
            raise ValueError("event batch exceeds 256 KiB")
        validated = [(event, *self._validate(event, scopes)) for event in events]
        accepted, duplicates = [], []
        with self._ingest_lock:
            if self._closing:
                raise RuntimeError("event ingestion is closing")
            batch = {}
            for event, identity, digest in validated:
                owner = self._sources.get(identity[:3], {}).get("principal")
                if owner is not None and owner != principal:
                    raise PermissionError("source session belongs to another principal")
                previous = batch.get(identity, self._dedup.get(identity))
                if previous is not None and previous != digest:
                    raise EventConflict(
                        "event identity was already used with different contents"
                    )
                batch[identity] = digest
            if len(self._dedup) + len(batch.keys() - self._dedup.keys()) > 100000:
                raise RuntimeError(
                    "event identity capacity exhausted; rotate the monitor recording context"
                )
            for event, identity, digest in validated:
                receipt = dict(
                    zip(
                        (
                            "source",
                            "source_instance_id",
                            "source_session_id",
                            "source_event_id",
                        ),
                        identity,
                    )
                )
                if identity in self._dedup:
                    duplicates.append(receipt)
                    continue
                source_key = identity[:3]
                if source_key not in self._recorders:
                    if len(self._recorders) >= 32:
                        raise RuntimeError("external source capacity exhausted")
                    self._recorders[source_key] = self._factory(
                        "external-"
                        + hashlib.sha256("/".join(source_key).encode()).hexdigest()[:16]
                    )
                recorder = self._recorders[source_key]
                normalized = {
                    **redact(event),
                    "principal": principal,
                    "received_at": time.time(),
                    "recording_id": recorder.id,
                    "content_digest": digest,
                }
                recorder.submit({"event": "harness.event", "envelope": normalized})
                self._dedup[identity] = digest
                with self._lock:
                    self._append(normalized)
                    self._project_external(normalized)
                accepted.append(receipt)
            return dict(
                accepted=accepted,
                duplicates=duplicates,
                persisted=False,
                cursor=self._cursor,
                epoch=self.epoch,
            )

    def events(self, principal, *, after=0, limit=100):
        if (
            type(after) is not int
            or after < 0
            or type(limit) is not int
            or not 1 <= limit <= 200
        ):
            raise ValueError("invalid cursor or page limit")
        with self._lock:
            earliest = self._events[0]["cursor"] if self._events else self._cursor + 1
            events = [
                event
                for event in self._events
                if event["cursor"] > after and event.get("principal") == principal
            ][:limit]
            cursor = events[-1]["cursor"] if events else self._cursor
            return dict(
                events=deepcopy(events),
                cursor=cursor,
                epoch=self.epoch,
                earliest_cursor=earliest,
                gap=after < earliest - 1 or after < self._drop_after_cursor,
                projection_dropped=self._dropped,
                more=any(
                    event["cursor"] > cursor and event.get("principal") == principal
                    for event in self._events
                ),
            )

    def snapshot(self, principal):
        with self._lock:
            events = [
                event for event in self._events if event.get("principal") == principal
            ]
            sources = [
                {
                    **deepcopy(source),
                    "stale": time.time() - source["last_received_at"] > 30,
                }
                for source in self._sources.values()
                if source["principal"] == principal
            ]
            links = {}
            for event in events:
                correlation = event.get("correlation", {})
                if correlation.get("tool_call_id") and correlation.get("call_id"):
                    links[
                        (
                            event["source"],
                            event.get("source_instance_id"),
                            event.get("source_session_id"),
                            correlation["tool_call_id"],
                        )
                    ] = correlation["call_id"]
            calls = {}
            for event in events:
                correlation = event.get("correlation", {})
                external_key = (
                    event["source"],
                    event.get("source_instance_id"),
                    event.get("source_session_id"),
                    correlation.get("tool_call_id"),
                )
                key = (
                    correlation.get("call_id")
                    or links.get(external_key)
                    or (
                        ":".join(str(x) for x in external_key)
                        if correlation.get("tool_call_id")
                        else None
                    )
                )
                if key is not None:
                    call = calls.setdefault(
                        key,
                        dict(key=key, call_id=correlation.get("call_id"), events=[]),
                    )
                    call["events"].append(deepcopy(event))
                    if event["source"] == "lia" and correlation.get("operation_id"):
                        call["operation_id"] = correlation["operation_id"]
            return dict(
                epoch=self.epoch,
                cursor=self._cursor,
                sources=sources,
                calls=list(calls.values()),
                external_progress="connected" if sources else "not_connected",
                events=deepcopy(events[-100:]),
                projection_dropped=self._dropped,
                history_url="/api/monitor/history",
                recovery_scope="completed RRD files only; an epoch change may include unpersisted gaps",
                earliest_cursor=self._events[0]["cursor"]
                if self._events
                else self._cursor + 1,
            )

    def close(self):
        with self._ingest_lock:
            self._closing = True
            recorders = list(self._recorders.values())
        for recorder in recorders:
            recorder.close()

    def recordings(self, principal):
        with self._lock:
            return set(self._recordings.get(principal, ()))

"""Durable operation admission metadata; robot evidence remains in record."""

import hashlib
import fcntl
import json
from pathlib import Path
import sqlite3
import threading
import uuid


from .contracts import Conflict


class AdmissionStore:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._owner = Path(path).with_suffix(".lock").open("a+")
        try:
            fcntl.flock(self._owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self._owner.close()
            raise
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, timeout=1.0, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute("""CREATE TABLE IF NOT EXISTS operations (
            id TEXT PRIMARY KEY, principal TEXT NOT NULL, session TEXT NOT NULL,
            key TEXT NOT NULL, digest TEXT NOT NULL, result TEXT NOT NULL,
            UNIQUE(principal, session, key))""")
        with self._db:
            for identity, encoded in self._db.execute(
                "SELECT id,result FROM operations"
            ).fetchall():
                result = json.loads(encoded)
                if result["state"] in ("accepted", "running"):
                    result.update(
                        state="unknown",
                        error="service restarted; execution outcome lost",
                        stop_confirmed=None,
                    )
                    if not result["submitted"]:
                        result["submitted"] = None
                    self._db.execute(
                        "UPDATE operations SET result=? WHERE id=?",
                        (json.dumps(result), identity),
                    )

    def accept(self, principal, session_id, name, key, arguments):
        if not isinstance(key, str) or not key.strip() or len(key) > 128:
            raise ValueError("request_key must contain 1..128 characters")
        encoded = json.dumps(
            [name, arguments], sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        with self._lock, self._db:
            previous = self._db.execute(
                "SELECT digest,result FROM operations WHERE principal=? AND session=? AND key=?",
                (principal, session_id, key),
            ).fetchone()
            if previous:
                if previous[0] != digest:
                    raise Conflict(
                        "request_key was already used with different parameters"
                    )
                return json.loads(previous[1]), False
            result = dict(
                operation_id=uuid.uuid4().hex,
                session_id=session_id,
                name=name,
                state="accepted",
                submitted=False,
                sequence_complete=False,
                feedback_reached=None,
                stop_confirmed=None,
                task_success=None,
            )
            self._db.execute(
                "INSERT INTO operations VALUES(?,?,?,?,?,?)",
                (
                    result["operation_id"],
                    principal,
                    session_id,
                    key,
                    digest,
                    json.dumps(result),
                ),
            )
        return result, True

    def lookup(self, principal, session_id, name, key, arguments):
        digest = hashlib.sha256(
            json.dumps(
                [name, arguments],
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()
        with self._lock:
            row = self._db.execute(
                "SELECT digest,result FROM operations WHERE principal=? AND session=? AND key=?",
                (principal, session_id, key),
            ).fetchone()
        if row is None:
            return None
        if row[0] != digest:
            raise Conflict("request_key was already used with different parameters")
        return json.loads(row[1])

    def update(self, identity, **values):
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT result FROM operations WHERE id=?", (identity,)
            ).fetchone()
            if row is None:
                raise KeyError(identity)
            result = {**json.loads(row[0]), **values}
            self._db.execute(
                "UPDATE operations SET result=? WHERE id=?",
                (json.dumps(result, allow_nan=False), identity),
            )
            return result

    def get(self, identity, principal):
        with self._lock:
            row = self._db.execute(
                "SELECT result FROM operations WHERE id=? AND principal=?",
                (identity, principal),
            ).fetchone()
            return json.loads(row[0]) if row else None

    def recordings(self, principal):
        with self._lock:
            rows = self._db.execute(
                "SELECT result FROM operations WHERE principal=?", (principal,)
            ).fetchall()
        return {
            value["recording_id"]
            for row in rows
            if (value := json.loads(row[0])).get("recording_id")
        }

    def close(self):
        with self._lock:
            self._db.close()
            self._owner.close()

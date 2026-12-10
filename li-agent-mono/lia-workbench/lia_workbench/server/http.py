"""Loopback-only delivery for execution and history; no robot imports."""

import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import secrets
import threading
from urllib.parse import parse_qs, unquote, urlsplit

from ..execution import Execution
from ..history import History
from ..visualization import ReplayServer


class WorkbenchServer:
    def __init__(
        self,
        root,
        *,
        experiment=None,
        config=None,
        project="experiments",
        name=None,
        host="127.0.0.1",
        port=8080,
        stop_timeout=5,
        web_dir=None,
        review=True,
    ):
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("Workbench only binds to localhost")
        self.web_dir = (
            Path(web_dir).expanduser().resolve() if web_dir is not None else None
        )
        if self.web_dir is not None and not self.web_dir.is_dir():
            raise ValueError("web_dir must be an existing frontend directory")
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.history = History(self.root)
        self.replay = ReplayServer()
        self.execution = (
            Execution(
                self.root,
                experiment,
                config=config,
                project=project,
                name=name,
                stop_timeout=stop_timeout,
                review=review,
            )
            if experiment
            else None
        )
        self.token = secrets.token_urlsafe(32)
        self._lease = (self.root / ".workbench.lock").open("a")
        self._thread = None
        self._closed = False
        self._operations = threading.Lock()
        try:
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.http = ThreadingHTTPServer((host, port), _Handler)
            self.http.daemon_threads = True
            self.http.workbench = self
        except BaseException:
            self._lease.close()
            raise
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(
                target=self.http.serve_forever, name="workbench-http", daemon=True
            )
            self._thread.start()
        return self

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._thread is not None:
            self.http.shutdown()
            self._thread.join(timeout=2)
        self.http.server_close()
        try:
            with self._operations:
                if self.execution is not None:
                    self.execution.close()
        finally:
            self.replay.close()
            self._lease.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


class _Handler(BaseHTTPRequestHandler):
    server_version = "LiaWorkbench"

    def log_message(self, *_):
        pass

    def _send(self, code, data, content_type="application/json", *, download=False):
        if content_type == "application/json" and not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; "
            "connect-src 'self' http://127.0.0.1:* http://localhost:*; worker-src 'self' blob:; "
            "frame-ancestors 'none'; base-uri 'none'",
        )
        if download:
            self.send_header(
                "Content-Disposition", 'attachment; filename="records.rrd"'
            )
        self.end_headers()
        self.wfile.write(data)

    def _local(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _artifact(self, path):
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        requested = self.headers.get("Range")
        if requested:
            import re

            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if match and any(match.groups()):
                left, right = match.groups()
                if left:
                    start, end = (
                        int(left),
                        min(int(right), size - 1) if right else size - 1,
                    )
                else:
                    start = max(0, size - int(right))
                code = 206
            if not match or not any(match.groups()) or start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        with path.open("rb") as stream:
            self.send_response(code)
            self.send_header(
                "Content-Type",
                mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            )
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            stream.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = stream.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_GET(self):
        if not self._local():
            self._send(403, {"error": "local Host required"})
            return
        try:
            self._get()
        except (KeyError, FileNotFoundError):
            self._send(404, {"error": "not found"})
        except (ValueError, TypeError) as error:
            self._send(400, {"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            self._send(500, {"error": str(error)})

    def _get(self):
        app = self.server.workbench
        url = urlsplit(self.path)
        path = unquote(url.path)
        query = {key: values[-1] for key, values in parse_qs(url.query).items()}
        if path == "/api/bootstrap":
            self._send(
                200,
                {
                    "token": app.token,
                    "root": str(app.root),
                    "experiment": app.execution.experiment if app.execution else None,
                    "config": app.execution.config if app.execution else {},
                },
            )
        elif path == "/api/execution":
            self._send(
                200,
                app.execution.status()
                if app.execution
                else {"phase": "idle", "run_id": None},
            )
        elif path == "/api/runs":
            self._send(
                200,
                app.history.list(
                    project=query.get("project"),
                    state=query.get("state"),
                    search=query.get("search", ""),
                    offset=int(query.get("offset", 0)),
                    limit=int(query.get("limit", 50)),
                ),
            )
        elif path.startswith("/api/runs/"):
            parts = path.split("/")[3:]
            run_id = parts[0]
            if len(parts) == 1:
                self._send(200, app.history.get(run_id))
            elif len(parts) == 2 and parts[1] == "records":
                self._send(
                    200,
                    app.history.records(
                        run_id,
                        offset=int(query.get("offset", 0)),
                        limit=int(query.get("limit", 10)),
                    ),
                )
            elif len(parts) == 2 and parts[1] == "series":
                self._send(
                    200,
                    app.history.series(
                        run_id,
                        field=query.get("field", ""),
                        limit=int(query.get("limit", 500)),
                    ),
                )
            elif len(parts) == 2 and parts[1] == "review":
                self._send(200, app.history.review(run_id))
            elif len(parts) == 2 and parts[1] == "visualization":
                value = app.history.visualization(run_id)
                try:
                    artifact = app.history.file(run_id)
                except (KeyError, FileNotFoundError, ValueError):
                    artifact = None
                if artifact is not None and artifact.is_file():
                    value = {
                        **value,
                        "state": "recorded",
                        "complete_history": True,
                        "source_url": app.replay.url(artifact, run_id),
                    }
                self._send(200, value)
            elif len(parts) == 2 and parts[1] == "events":
                self._send(
                    200,
                    app.history.events(
                        run_id,
                        offset=int(query.get("offset", 0)),
                        limit=int(query.get("limit", 50)),
                        event=query.get("event"),
                        stage=query.get("stage"),
                    ),
                )
            elif len(parts) >= 3 and parts[1] == "artifacts":
                self._artifact(app.history.artifact(run_id, "/".join(parts[2:])))
            elif len(parts) == 2 and parts[1] == "download":
                file = app.history.file(run_id)
                self._artifact(file)
            else:
                raise KeyError(path)
        elif (
            app.web_dir is not None and path != "/api" and not path.startswith("/api/")
        ):
            asset = (app.web_dir / (path.lstrip("/") or "index.html")).resolve()
            if not asset.is_relative_to(app.web_dir) or not asset.is_file():
                raise KeyError(path)
            content_type = (
                mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
            )
            if content_type.startswith("text/"):
                content_type += "; charset=utf-8"
            self._send(200, asset.read_bytes(), content_type)
        else:
            raise KeyError(path)

    def do_POST(self):
        app = self.server.workbench
        if (
            not self._local()
            or not secrets.compare_digest(
                self.headers.get("X-Workbench-Token", ""), app.token
            )
            or self.headers.get("Origin", app.url)
            not in (app.url, f"http://localhost:{self.server.server_port}")
        ):
            self._send(403, {"error": "local request token required"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if (
                not 0 < length <= 65536
                or self.headers.get_content_type() != "application/json"
            ):
                raise ValueError("a JSON object of at most 64 KiB is required")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("body must be an object")
            with app._operations:
                if app._closed:
                    raise RuntimeError("Workbench is closing")
                if app.execution is None:
                    raise RuntimeError(
                        "no experiment configured; start Workbench with an experiment"
                    )
                if self.path == "/api/execution/setup":
                    if set(body) - {"config"}:
                        raise ValueError(
                            "setup only accepts config; experiment is selected at service startup"
                        )
                    result = app.execution.setup(config=body.get("config"))
                elif self.path == "/api/execution/start" and not body:
                    result = app.execution.start()
                elif self.path == "/api/execution/stop" and not body:
                    result = app.execution.stop()
                else:
                    raise KeyError(self.path)
            self._send(200, result)
        except KeyError:
            self._send(404, {"error": "not found"})
        except (ValueError, TypeError) as error:
            self._send(400, {"error": str(error)})
        except RuntimeError as error:
            self._send(409, {"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            self._send(500, {"error": str(error)})

"""The same WebSocket framing over local Unix sockets and network TCP/TLS."""

import math
from pathlib import Path
import ssl
from urllib.parse import unquote, urlsplit

from websockets.sync.client import connect as ws_connect, unix_connect

from .codec import MAX_SIZE


def positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def endpoint_parts(endpoint):
    url = urlsplit(endpoint)
    if (
        url.scheme == "unix"
        and not url.netloc
        and url.path
        and not (url.query or url.fragment)
    ):
        return url, unquote(url.path)
    if (
        url.scheme in {"ws", "wss"}
        and url.hostname
        and url.port is not None
        and not (url.username or url.password or url.query or url.fragment)
        and url.path in {"", "/"}
    ):
        return url, None
    raise ValueError("endpoint must be unix:///absolute/path or ws[s]://host:port")


def dial(endpoint, *, timeout_s=30.0, heartbeat_s=1.0, ssl_context=None, token=None):
    url, path = endpoint_parts(endpoint)
    options = dict(
        open_timeout=positive(timeout_s, "timeout_s"),
        close_timeout=1,
        ping_interval=positive(heartbeat_s, "heartbeat_s"),
        ping_timeout=heartbeat_s * 3,
        max_size=MAX_SIZE,
        compression=None,
    )
    if token:
        options["additional_headers"] = {"Authorization": f"Bearer {token}"}
    if path is not None:
        return unix_connect(path, **options)
    if url.scheme == "wss":
        options["ssl"] = ssl_context or ssl.create_default_context()
    return ws_connect(endpoint, proxy=None, **options)


def listen(handler, endpoint, *, heartbeat_s=1.0, ssl_context=None, token=None):
    import hmac
    from http import HTTPStatus
    from websockets.sync.server import serve, unix_serve

    url, path = endpoint_parts(endpoint)

    def authenticate(connection, request):
        if token and not hmac.compare_digest(
            request.headers.get("Authorization", ""), f"Bearer {token}"
        ):
            return connection.respond(
                HTTPStatus.UNAUTHORIZED, "authentication required\n"
            )

    options = dict(
        ping_interval=positive(heartbeat_s, "heartbeat_s"),
        ping_timeout=heartbeat_s * 3,
        close_timeout=1,
        open_timeout=5,
        max_size=MAX_SIZE,
        max_queue=4,
        compression=None,
        origins=[None],
        process_request=authenticate,
    )
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        server = unix_serve(handler, path, **options)
        Path(path).chmod(0o600)
        return server, endpoint
    if url.scheme == "wss" and ssl_context is None:
        raise ValueError("wss listener requires an SSLContext with a certificate")
    server = serve(handler, url.hostname, url.port, ssl=ssl_context, **options)
    port = server.socket.getsockname()[1]
    host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
    return server, f"{url.scheme}://{host}:{port}"

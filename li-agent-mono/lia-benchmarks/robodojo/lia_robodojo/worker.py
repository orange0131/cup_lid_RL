"""Launch with the official Python; the bridge channel is separate from Kit logs."""

import json
import os
from pathlib import Path
import socket
import traceback

from .configuration import RunConfig
from .protocol import receive, send
from .session import WorkerSession


def main():
    data = json.loads(os.environ["LIA_ROBODOJO_CONFIG"])
    native_dir = Path(data.pop("native_dir"))
    config = RunConfig(**data)
    sock = socket.socket(fileno=int(os.environ["LIA_ROBODOJO_FD"]))
    backend = None
    exit_code = 1
    try:
        # Errors during expensive startup still get a typed response to describe().
        request = receive(sock, 3600)
        try:
            if config.synthetic:
                from .synthetic import SyntheticBackend

                backend = SyntheticBackend(config, native_dir)
            else:
                from .native import NativeBackend

                backend = NativeBackend(config, native_dir, defer_initialize=True)
                backend.initialize()
            session = WorkerSession(backend)
            response = session.dispatch(request)
        except Exception as exc:
            response = {
                "version": 1,
                "id": request.get("id"),
                "ok": False,
                "error": {
                    "code": "startup",
                    "message": f"{type(exc).__name__}: {exc}",
                    "fatal": True,
                },
            }
            send(sock, response, config.timeout_s)
            raise
        send(sock, response, config.timeout_s)
        while not session.closed:
            request = receive(sock, 3600)
            response = session.dispatch(request)
            send(sock, response, config.timeout_s)
        exit_code = 0 if response["ok"] else 1
    except BaseException:
        traceback.print_exc()
    finally:
        try:
            if backend is not None:
                if config.synthetic:
                    backend.close()
                else:
                    exit_code = backend.close(exit_code=exit_code) or exit_code
        except Exception:
            traceback.print_exc()
            exit_code = 1
        finally:
            sock.close()
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()

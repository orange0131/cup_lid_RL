"""Independent authenticated HTTP and SSE observation; never renews control leases."""

import asyncio
import json
import base64
import re

from starlette.responses import JSONResponse, StreamingResponse, FileResponse, Response
from starlette.routing import Route

from .projection import EventConflict
from ..calls import Calls


def routes(application):
    calls = Calls(4, 16)

    async def recording(request):
        identity = request.path_params["recording_id"]
        artifacts = await calls.run(application.artifacts, request.state.principal)
        if not re.fullmatch("[0-9a-f]{32}", identity) or identity not in {
            item["recording_id"] for item in artifacts
        }:
            return JSONResponse({"error": "recording not found"}, status_code=404)
        candidates = list(application.config.root.glob(f"run-*-{identity}/records.rrd"))
        if not candidates:
            return JSONResponse(
                {"error": "recording is not finalized"}, status_code=409
            )
        path = candidates[0]
        if (
            path.is_symlink()
            or path.parent.is_symlink()
            or path.resolve().parent.parent != application.config.root
        ):
            return JSONResponse({"error": "invalid artifact"}, status_code=404)
        return FileResponse(path, media_type="application/octet-stream")

    async def observation(request):
        try:
            camera = request.path_params.get("camera")
            value = application.observation(
                request.path_params["session_id"],
                request.state.principal,
                camera=camera,
            )
            if camera is not None:
                return Response(
                    base64.b64decode(value["data"]),
                    media_type=value["mime_type"],
                    headers={"Cache-Control": "no-store"},
                )
            return JSONResponse(value)
        except (KeyError, RuntimeError, StopIteration):
            return JSONResponse({"error": "observation not found"}, status_code=404)

    async def historical(request):
        from .archive import history

        try:
            artifacts = await calls.run(application.artifacts, request.state.principal)
            value = await calls.run(
                history,
                application.config.root,
                request.state.principal,
                offset=int(request.query_params.get("offset", "0")),
                limit=int(request.query_params.get("limit", "100")),
                visible_recordings=[item["recording_id"] for item in artifacts],
            )
            return JSONResponse(value)
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=400)

    async def snapshot(request):
        return JSONResponse(
            await calls.run(application.snapshot, request.state.principal)
        )

    async def events(request):
        principal = request.state.principal
        try:
            if request.method == "POST":
                size = 0
                chunks = []
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > 256 * 1024:
                        return JSONResponse(
                            {"error": "event batch exceeds 256 KiB"}, status_code=413
                        )
                    chunks.append(chunk)
                body = json.loads(b"".join(chunks))
                if not isinstance(body, dict) or set(body) != {"events"}:
                    raise ValueError("body must contain only events")
                scopes = application.config.source_scopes.get(principal, [])
                result = await calls.run(
                    application.monitor.ingest, body["events"], principal, scopes
                )
            else:
                result = await calls.run(
                    application.monitor.events,
                    principal,
                    after=int(request.query_params.get("after", "0")),
                    limit=int(request.query_params.get("limit", "100")),
                )
                if (
                    request.query_params.get("epoch", result["epoch"])
                    != result["epoch"]
                ):
                    result["gap"] = True
            return JSONResponse(result)
        except EventConflict as error:
            return JSONResponse({"error": str(error)}, status_code=409)
        except PermissionError as error:
            return JSONResponse({"error": str(error)}, status_code=403)
        except (ValueError, KeyError, TypeError) as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        except RuntimeError as error:
            return JSONResponse({"error": str(error)}, status_code=503)

    async def stream(request):
        try:
            cursor = int(request.query_params.get("after", "0"))
            if cursor < 0:
                raise ValueError
        except ValueError:
            return JSONResponse({"error": "invalid cursor"}, status_code=400)
        principal = request.state.principal

        async def generate():
            nonlocal cursor
            while not await request.is_disconnected():
                page = await calls.run(
                    application.monitor.events, principal, after=cursor
                )
                if request.query_params.get("epoch", page["epoch"]) != page["epoch"]:
                    page["gap"] = True
                cursor = page["cursor"]
                yield (
                    "event: update\nid: "
                    + str(cursor)
                    + "\ndata: "
                    + json.dumps(page)
                    + "\n\n"
                )
                await asyncio.sleep(0.5)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return [
        Route("/api/monitor/snapshot", snapshot),
        Route("/api/monitor/events", events, methods=["GET", "POST"]),
        Route("/api/monitor/stream", stream),
        Route("/api/monitor/history", historical),
        Route("/api/monitor/recordings/{recording_id}/records.rrd", recording),
        Route("/api/monitor/sessions/{session_id}/observation", observation),
        Route("/api/monitor/sessions/{session_id}/images/{camera}", observation),
    ]

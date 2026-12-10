"""Official Streamable HTTP MCP delivery for the independent robot application."""

from contextlib import asynccontextmanager
import hashlib
import hmac
import json
from pathlib import Path
from urllib.parse import urlparse

import jsonschema
from mcp import types
from mcp.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import (
    TransportSecuritySettings,
    TransportSecurityMiddleware,
)
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse
from starlette.routing import Mount, Route

from .tools import TOOLS
from ..calls import Calls, CapacityError


class Access:
    def __init__(self, app, config, security):
        self.app = app
        self.security = TransportSecurityMiddleware(security)
        self.tokens = {}
        for principal, filename in config.token_files.items():
            path = Path(filename)
            if path.stat().st_mode & 0o077:
                raise ValueError(
                    "token files must not be accessible by group or others"
                )
            token = path.read_text().strip()
            if len(token) < 24:
                raise ValueError("access tokens require at least 24 characters")
            self.tokens[principal] = hashlib.sha256(token.encode()).digest()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rejection = await self.security.validate_request(Request(scope))
        if rejection is not None:
            return await rejection(scope, receive, send)
        principal = "local"
        if self.tokens:
            header = Request(scope).headers.get("authorization", "")
            token = header[7:] if header.startswith("Bearer ") else ""
            digest = hashlib.sha256(token.encode()).digest()
            principal = next(
                (
                    name
                    for name, expected in self.tokens.items()
                    if hmac.compare_digest(digest, expected)
                ),
                None,
            )
            if principal is None:
                return await JSONResponse({"error": "unauthorized"}, status_code=401)(
                    scope, receive, send
                )
        scope.setdefault("state", {})["principal"] = principal
        await self.app(scope, receive, send)


def create_app(application):
    requests, safety = Calls(8, 32), Calls(4, 16)
    config = application.config
    origin = config.public_url or f"http://{config.host}:{config.port}"
    host = urlparse(origin).netloc
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[host]
        if config.public_url
        else ["127.0.0.1:*", "localhost:*", "[::1]:*"],
        allowed_origins=[origin],
    )
    server = Server(
        "Lia robot tools",
        version="0.1.0",
        instructions="Discover robot capabilities, open and explicitly prepare control. Renew before lease expiry. Operation completion, measured arrival, stopping, recording and task success are distinct facts. This service never runs experiments.",
    )

    @server.list_tools()
    async def list_tools():
        return [
            types.Tool(name=name, description=description, inputSchema=parameters)
            for name, (description, parameters) in TOOLS.items()
        ]

    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        principal = server.request_context.request.state.principal
        try:
            if name not in TOOLS:
                raise ValueError("unknown tool")
            jsonschema.validate(arguments, TOOLS[name][1])
        except (ValueError, jsonschema.ValidationError) as error:
            function, args = (
                application.reject,
                (name, arguments, principal, str(error).split("\n")[0]),
            )
        else:
            function, args = application.call, (name, arguments, principal)
        pool = (
            safety
            if name
            in ("robot_stop", "operation_cancel", "control_close", "control_renew")
            else requests
        )
        try:
            result = await pool.run(function, *args)
        except CapacityError as error:
            result = application.reject(
                name, arguments, principal, str(error), code="busy"
            )
        images = result.get("images", [])
        public = (
            {
                **result,
                "images": [
                    {key: value for key, value in frame.items() if key != "data"}
                    for frame in images
                ],
            }
            if images
            else result
        )
        content = [
            types.TextContent(
                type="text",
                text=json.dumps(public, ensure_ascii=False, allow_nan=False),
            )
        ]
        content.extend(
            types.ImageContent(
                type="image", mimeType=frame["mime_type"], data=frame["data"]
            )
            for frame in images
        )
        return types.CallToolResult(
            content=content, structuredContent=public, isError="error" in result
        )

    manager = StreamableHTTPSessionManager(
        server,
        stateless=True,
        json_response=True,
        security_settings=security,
        max_request_body_size=1024 * 1024,
    )

    class Endpoint:
        async def __call__(self, scope, receive, send):
            await manager.handle_request(scope, receive, send)

    endpoint = Endpoint()

    @asynccontextmanager
    async def lifespan(app):
        async with manager.run():
            yield

    from ..monitor.http import routes

    async def overloaded(request, error):
        return JSONResponse({"error": str(error)}, status_code=503)

    app = Starlette(
        routes=[
            Route("/mcp", endpoint=endpoint, methods=["GET", "POST", "DELETE"]),
            Mount("/mcp", app=endpoint),
            *routes(application),
        ],
        lifespan=lifespan,
        exception_handlers={CapacityError: overloaded},
    )
    if config.web_dir:
        from starlette.staticfiles import StaticFiles

        async def home(request):
            return RedirectResponse("/index.html#agents")

        app.routes.append(Route("/", home))
        app.routes.append(
            Mount("/", app=StaticFiles(directory=config.web_dir, html=True))
        )
    return Access(app, config, security)

import asyncio
import json
import os
import math
from pathlib import Path
import time
import uuid

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def main():
    config = json.loads(Path(__file__).with_name("agent.json").read_text())
    robot_id = next(iter(config["robots"]))
    target_path = os.environ.get("LIA_MCP_TARGET")
    target = json.loads(Path(target_path).read_text()) if target_path else None
    if target is not None:
        values = target["targets"]
        if not values or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values.values()
        ):
            raise ValueError(
                "Fill every target joint with a finite number from the latest observation before running."
            )
    host = config.get("host", "127.0.0.1")
    if ":" in host:
        host = f"[{host}]"
    origin = config.get("public_url") or f"http://{host}:{config.get('port', 8090)}"
    async with streamable_http_client(origin.rstrip("/") + "/mcp") as (read, write, _):
        async with ClientSession(read, write) as client:
            await client.initialize()
            print([tool.name for tool in (await client.list_tools()).tools])

            async def call(name, **arguments):
                result = await client.call_tool(name, arguments)
                value = result.structuredContent
                if result.isError:
                    raise RuntimeError(json.dumps(value, ensure_ascii=False))
                return value

            print(await call("robots_list"))
            description = await call("robot_describe", robot_id=robot_id)
            print(json.dumps(description, ensure_ascii=False))
            session = await call("control_open", robot_id=robot_id)
            sid = session["session_id"]

            async def wait_operation(operation):
                deadline = time.monotonic() + 120
                renew_at = time.monotonic() + 10
                while operation["state"] in ("accepted", "running"):
                    if time.monotonic() >= deadline:
                        await call(
                            "operation_cancel", operation_id=operation["operation_id"]
                        )
                        raise TimeoutError(
                            "operation requires inspection after cancellation"
                        )
                    if time.monotonic() >= renew_at:
                        await call("control_renew", session_id=sid)
                        renew_at = time.monotonic() + 10
                    await asyncio.sleep(0.1)
                    operation = await call(
                        "operation_status", operation_id=operation["operation_id"]
                    )
                if operation["state"] != "succeeded":
                    raise RuntimeError(json.dumps(operation, ensure_ascii=False))
                return operation

            try:
                await wait_operation(
                    await call(
                        "control_prepare", session_id=sid, request_key=uuid.uuid4().hex
                    )
                )
                print(await call("robot_observe", session_id=sid))
                if target is not None:
                    result = await wait_operation(
                        await call(
                            "robot_move_joints",
                            session_id=sid,
                            request_key=uuid.uuid4().hex,
                            group=target["group"],
                            targets=target["targets"],
                        )
                    )
                    print(result)
                    if result.get("feedback_reached") is not True:
                        raise RuntimeError("no measured arrival evidence")
                    print(await call("robot_observe", session_id=sid))
            finally:
                try:
                    stopped = await call("robot_stop", session_id=sid)
                    print({"stop": stopped})
                    if stopped.get("stop_confirmed") is not True:
                        raise RuntimeError("stop is unconfirmed")
                finally:
                    print({"close": await call("control_close", session_id=sid)})


if __name__ == "__main__":
    asyncio.run(main())

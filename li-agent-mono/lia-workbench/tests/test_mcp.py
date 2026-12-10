import asyncio
import socket
import threading

import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from lia_workbench.agent.config import AgentConfig, RobotConfig
from lia_workbench.agent.composition import create_application
from lia_workbench.agent.mcp.server import create_app


def test_standard_client_discovers_tools_without_daemon_or_experiments(tmp_path):
    async def run():
        web = tmp_path / "web"
        web.mkdir()
        (web / "index.html").write_text("<html>monitor</html>")
        config = AgentConfig(
            root=tmp_path / "records",
            endpoint="unix://" + str(tmp_path / "absent.sock"),
            robots={"mock": RobotConfig()},
            web_dir=web,
        )
        with create_application(config) as application:
            app = create_app(application)
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            runtime = uvicorn.Server(uvicorn.Config(app, log_level="error"))
            thread = threading.Thread(
                target=lambda: runtime.run(sockets=[sock]), daemon=True
            )
            thread.start()
            while not runtime.started:
                await asyncio.sleep(0.01)
            try:
                async with (
                    streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (
                        read,
                        write,
                        _,
                    ),
                    ClientSession(read, write) as client,
                ):
                    initialized = await client.initialize()
                    assert initialized.protocolVersion == "2025-11-25"
                    tools = await client.list_tools()
                    names = {tool.name for tool in tools.tools}
                    assert {
                        "control_prepare",
                        "robot_move_joints",
                        "robot_fk",
                        "robot_ik",
                        "robot_execute_plan",
                        "recording_events",
                    } <= names
                    assert not any("experiment" in name for name in names)
                    result = await client.call_tool(
                        "control_open", {"robot_id": "mock"}
                    )
                    assert result.structuredContent["phase"] == "open"
                    assert result.structuredContent["call_id"] in result.content[0].text
                    unavailable = await client.call_tool("robots_list", {})
                    assert (
                        unavailable.isError
                        and unavailable.structuredContent["error"]["code"]
                        == "unavailable"
                    )
                    invalid = await client.call_tool(
                        "robot_move_joints", {"targets": {}}
                    )
                    assert (
                        invalid.isError
                        and invalid.structuredContent["error"]["code"]
                        == "invalid_argument"
                    )
                    history = await client.call_tool("recording_events", {})
                    assert any(
                        e.get("name") == "robot_move_joints"
                        for e in history.structuredContent["events"]
                    )
            finally:
                runtime.should_exit = True
                await asyncio.to_thread(thread.join, 5)

    asyncio.run(run())


def test_monitor_routes_share_host_origin_checks_and_scoped_ingestion(tmp_path):
    import httpx

    async def run():
        config = AgentConfig(
            root=tmp_path,
            endpoint="unix:///absent",
            robots={"mock": RobotConfig()},
            source_scopes={
                "local": [
                    {
                        "source": "synthetic-b",
                        "source_instance_id": "test",
                        "source_session_id": "task",
                    }
                ]
            },
        )
        with create_application(config) as application:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(application)),
                base_url="http://127.0.0.1:8090",
            ) as client:
                assert (
                    await client.get(
                        "/api/monitor/snapshot", headers={"Host": "evil.example"}
                    )
                ).status_code == 421
                assert (
                    await client.get(
                        "/api/monitor/snapshot",
                        headers={"Origin": "https://evil.example"},
                    )
                ).status_code == 403
                event = dict(
                    schema_version=1,
                    source="synthetic-b",
                    source_instance_id="test",
                    source_session_id="task",
                    source_event_id="1",
                    source_sequence=1,
                    timestamp=None,
                    type="task.status",
                    correlation={},
                    data={"status": "running"},
                )
                first = await client.post(
                    "/api/monitor/events", json={"events": [event]}
                )
                assert first.status_code == 200 and first.json()["persisted"] is False
                duplicate = await client.post(
                    "/api/monitor/events", json={"events": [event]}
                )
                assert duplicate.json()["duplicates"][0]["source_event_id"] == "1"
                snapshot = (await client.get("/api/monitor/snapshot")).json()
                assert snapshot["sources"][0]["status"] == "running"
                assert snapshot["sessions"] == []

    asyncio.run(run())


def test_bearer_identity_protects_original_recordings_and_cached_images(tmp_path):
    import base64
    import httpx

    async def run():
        tokens = {name: name * 12 for name in ("alice", "bob")}
        files = {}
        for name, token in tokens.items():
            path = tmp_path / name
            path.write_text(token)
            path.chmod(0o600)
            files[name] = str(path)
        scopes = {
            name: [
                {
                    "source": "synthetic-b",
                    "source_instance_id": name,
                    "source_session_id": "task",
                }
            ]
            for name in tokens
        }
        config = AgentConfig(
            root=tmp_path / "records",
            endpoint="unix:///absent",
            robots={"mock": RobotConfig()},
            token_files=files,
            source_scopes=scopes,
        )
        with create_application(config) as application:
            own = application.call("control_open", {"robot_id": "mock"}, "alice")[
                "session_id"
            ]
            application._observations[own] = {
                "images": [
                    {
                        "camera": "cam",
                        "mime_type": "image/png",
                        "data": base64.b64encode(b"image-bytes").decode(),
                    }
                ]
            }
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(application)),
                base_url="http://127.0.0.1:8090",
            ) as client:
                assert (await client.get("/api/monitor/snapshot")).status_code == 401
                for name, token in tokens.items():
                    event = dict(
                        schema_version=1,
                        source="synthetic-b",
                        source_instance_id=name,
                        source_session_id="task",
                        source_event_id="1",
                        timestamp=None,
                        type="task.status",
                        correlation={},
                        data={"status": "running", "private_label": name},
                    )
                    result = await client.post(
                        "/api/monitor/events",
                        json={"events": [event]},
                        headers={"Authorization": "Bearer " + token},
                    )
                    assert result.status_code == 200
                application.monitor.close()
                for name, token in tokens.items():
                    headers = {"Authorization": "Bearer " + token}
                    other = "alice" if name == "bob" else "bob"
                    artifact = application.artifacts(name)[0]
                    assert (
                        await client.get(artifact["path"], headers=headers)
                    ).status_code == 200
                    assert (
                        await client.get(
                            application.artifacts(other)[0]["path"], headers=headers
                        )
                    ).status_code == 404
                    assert (
                        await client.get(
                            "/api/monitor/recordings/"
                            + application._recording.id
                            + "/records.rrd",
                            headers=headers,
                        )
                    ).status_code == 404
                    image = await client.get(
                        f"/api/monitor/sessions/{own}/images/cam", headers=headers
                    )
                    assert image.status_code == (200 if name == "alice" else 404)

    asyncio.run(run())


def test_saturated_monitor_workers_do_not_delay_mcp_renew_or_stop(
    tmp_path, monkeypatch
):
    import httpx
    import time

    async def run():
        release = threading.Event()
        entered = threading.Event()
        count = 0

        def blocked(*args, **kwargs):
            nonlocal count
            count += 1
            if count >= 4:
                entered.set()
            assert release.wait(10)
            return {"accepted": [], "duplicates": [], "persisted": False, "cursor": 0}

        config = AgentConfig(
            root=tmp_path / "records",
            endpoint="unix:///absent",
            robots={"mock": RobotConfig()},
        )
        with create_application(config) as application:
            monkeypatch.setattr(application.monitor, "ingest", blocked)
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            runtime = uvicorn.Server(
                uvicorn.Config(create_app(application), log_level="error")
            )
            thread = threading.Thread(
                target=lambda: runtime.run(sockets=[sock]), daemon=True
            )
            thread.start()
            while not runtime.started:
                await asyncio.sleep(0.01)
            pending = []
            try:
                async with (
                    httpx.AsyncClient(
                        base_url=f"http://127.0.0.1:{port}", timeout=15
                    ) as http,
                    streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (
                        read,
                        write,
                        _,
                    ),
                    ClientSession(read, write) as client,
                ):
                    await client.initialize()
                    opened = (
                        await client.call_tool("control_open", {"robot_id": "mock"})
                    ).structuredContent
                    pending = [
                        asyncio.create_task(
                            http.post("/api/monitor/events", json={"events": []})
                        )
                        for _ in range(48)
                    ]
                    deadline = time.monotonic() + 3
                    while not entered.is_set():
                        assert time.monotonic() < deadline
                        await asyncio.sleep(0.01)
                    started = time.monotonic()
                    renewed = await asyncio.wait_for(
                        client.call_tool(
                            "control_renew", {"session_id": opened["session_id"]}
                        ),
                        2,
                    )
                    stopped = await asyncio.wait_for(
                        client.call_tool(
                            "robot_stop", {"session_id": opened["session_id"]}
                        ),
                        2,
                    )
                    assert not renewed.isError and not stopped.isError
                    assert time.monotonic() - started < 2
                    release.set()
                    responses = await asyncio.gather(*pending)
                    assert any(response.status_code == 503 for response in responses)
                    assert count <= 16
            finally:
                release.set()
                await asyncio.gather(*pending, return_exceptions=True)
                runtime.should_exit = True
                await asyncio.to_thread(thread.join, 5)

    asyncio.run(run())

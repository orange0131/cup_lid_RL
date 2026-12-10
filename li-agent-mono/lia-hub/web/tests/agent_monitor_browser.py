"""Read-only browser acceptance against an isolated synthetic monitor service."""

import argparse
import base64
from copy import deepcopy
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import struct
import tempfile
import threading
import time
import zlib
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

from websockets.sync.client import connect


class Fixture:
    def __init__(self):
        self.epoch = "synthetic-epoch-1"
        self.events = []
        self.sources = []
        self.requests = []
        self.offline = False
        self.gap = False
        self.experiments = False
        self.observation_failed = False
        self.sessions = [
            dict(
                session_id="control-1",
                robot_id="synthetic-robot",
                phase="moving",
                prepared=True,
                stop_confirmed=False,
                lease_remaining_s=42,
                recording_id="record-1",
            )
        ]
        self.recording = dict(
            recording_id="record-1",
            state="recording",
            durable_complete=False,
            artifacts=[dict(path="/evidence/record", available=True)],
        )
        self.sessions[0]["observation_url"] = (
            "/api/monitor/sessions/control-1/observation"
        )
        self.recording["artifacts"].append(
            dict(path="/unavailable-record", available=False)
        )
        self.observation = dict(
            positions={"joint_1": 0.1},
            source_time=12.5,
            clock_id="synthetic-clock",
            synchronized=False,
            images=[
                dict(
                    camera="synthetic-camera",
                    source_time=12.4,
                    clock_id="synthetic-clock",
                    url="/api/monitor/sessions/control-1/images/synthetic-camera",
                )
            ],
        )
        self.add(
            "lia",
            "tool.started",
            dict(name="robot_move_joints", arguments={"targets": {"joint_1": 0.2}}),
            call_id="call-1",
            operation_id="op-1",
        )

    def add(self, source, kind, data, sequence=None, **correlation):
        cursor = len(self.events) + 1
        event = dict(
            cursor=cursor,
            source=source,
            type=kind,
            correlation=correlation,
            data=data,
            received_at=time.time(),
        )
        if source != "lia":
            event.update(
                source_instance_id="synthetic-instance",
                source_session_id="synthetic-session",
                source_event_id=f"event-{cursor}",
                timestamp=None,
            )
            if sequence is not None:
                event["source_sequence"] = sequence
            item = next(
                (item for item in self.sources if item["source"] == source), None
            )
            if item is None:
                item = dict(
                    source=source,
                    source_instance_id="synthetic-instance",
                    source_session_id="synthetic-session",
                    status="unknown",
                    source_sequence=None,
                )
                self.sources.append(item)
            item.update(
                last_received_at=event["received_at"], ordering_unknown=sequence is None
            )
            if (
                sequence is None
                or item["source_sequence"] is None
                or sequence >= item["source_sequence"]
            ):
                if kind in ("task.status", "task.progress", "task.result"):
                    item[kind.split(".")[1]] = (
                        data.get("status") if kind == "task.status" else data
                    )
                    if sequence is not None:
                        item["source_sequence"] = sequence
        self.events.append(event)

    def snapshot(self):
        links = {}
        for event in self.events:
            corr = event["correlation"]
            if corr.get("tool_call_id") and corr.get("call_id"):
                links[(event["source"], corr["tool_call_id"])] = corr["call_id"]
        calls = {}
        for event in self.events:
            corr = event["correlation"]
            key = (
                corr.get("call_id")
                or links.get((event["source"], corr.get("tool_call_id")))
                or (
                    f"{event['source']}:{corr['tool_call_id']}"
                    if corr.get("tool_call_id")
                    else None
                )
            )
            if key:
                item = calls.setdefault(
                    key, dict(key=key, call_id=corr.get("call_id"), events=[])
                )
                item["events"].append(event)
                if corr.get("operation_id"):
                    item["operation_id"] = corr["operation_id"]
        return deepcopy(
            dict(
                epoch=self.epoch,
                cursor=len(self.events),
                earliest_cursor=1,
                sources=self.sources,
                calls=list(calls.values()),
                events=self.events[-100:],
                external_progress="connected" if self.sources else "not_connected",
                sessions=self.sessions,
                recording=self.recording,
            )
        )

    def page(self, after, epoch):
        events = self.events[after : after + 2]
        if not events and self.events:
            events = [self.events[-1]]
        cursor = events[-1]["cursor"] if events else len(self.events)
        return dict(
            events=events,
            cursor=cursor,
            epoch=self.epoch,
            gap=self.gap or epoch != self.epoch,
            more=cursor < len(self.events),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = Fixture()
    dist = Path(__file__).resolve().parents[1] / "dist"

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(dist), **kwargs)

        def log_message(self, *_args):
            pass

        def do_POST(self):
            fixture.requests.append(dict(method="POST", path=self.path))
            self.send_error(405)

        def do_GET(self):
            fixture.requests.append(dict(method="GET", path=self.path))
            parsed = urlparse(self.path)
            if not parsed.path.startswith("/api/"):
                return super().do_GET()
            if fixture.offline:
                self.send_error(503)
                return
            if parsed.path == "/api/monitor/sessions/control-1/images/synthetic-camera":

                def chunk(kind, data):
                    return (
                        struct.pack("!I", len(data))
                        + kind
                        + data
                        + struct.pack("!I", zlib.crc32(kind + data))
                    )

                pixels = b"".join(
                    b"\x00"
                    + bytes(
                        channel
                        for x in range(320)
                        for channel in (30 + x // 2, 80 + y // 2, 120)
                    )
                    for y in range(180)
                )
                data = (
                    b"\x89PNG\r\n\x1a\n"
                    + chunk(b"IHDR", struct.pack("!2I5B", 320, 180, 8, 2, 0, 0, 0))
                    + chunk(b"IDAT", zlib.compress(pixels))
                    + chunk(b"IEND", b"")
                )
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                self.wfile.write(data)
                return
            query = parse_qs(parsed.query)
            after = int(query.get("after", [0])[0])
            epoch = query.get("epoch", [fixture.epoch])[0]
            if parsed.path == "/api/monitor/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while not fixture.offline:
                        page = fixture.page(after, epoch)
                        self.wfile.write(
                            (
                                "event: update\ndata: " + json.dumps(page) + "\n\n"
                            ).encode()
                        )
                        self.wfile.flush()
                        after = page["cursor"]
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if parsed.path == "/api/monitor/snapshot":
                value = fixture.snapshot()
                fixture.gap = False
            elif parsed.path == "/api/monitor/events":
                value = fixture.page(after, epoch)
            elif parsed.path == "/api/monitor/sessions/control-1/observation":
                if fixture.observation_failed:
                    self.send_error(503)
                    return
                value = fixture.observation
            elif fixture.experiments and parsed.path == "/api/bootstrap":
                value = dict(
                    token="mock",
                    root="/mock",
                    experiment="read-only navigation fixture",
                    config={},
                )
            elif fixture.experiments and parsed.path == "/api/execution":
                value = dict(phase="idle")
            elif fixture.experiments and parsed.path == "/api/runs":
                value = dict(items=[], total=0)
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/#agents"
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise RuntimeError("Chrome or Chromium is required")
    results, errors = [], []
    with tempfile.TemporaryDirectory(prefix="lia-monitor-browser-") as directory:
        with (args.output / "chrome.log").open("w") as log:
            process = subprocess.Popen(
                [
                    chrome,
                    "--headless",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--no-first-run",
                    "--remote-debugging-port=0",
                    f"--user-data-dir={directory}",
                    "about:blank",
                ],
                stdout=log,
                stderr=log,
            )
            try:
                port_file = Path(directory) / "DevToolsActivePort"
                deadline = time.monotonic() + 15
                while not port_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                port = int(port_file.read_text().splitlines()[0])
                with urlopen(f"http://127.0.0.1:{port}/json/list") as response:
                    page = next(
                        page for page in json.load(response) if page["type"] == "page"
                    )
                with connect(page["webSocketDebuggerUrl"], max_size=16 * 1024**2) as ws:
                    counter = 0

                    def call(method, params=None):
                        nonlocal counter
                        counter += 1
                        ws.send(
                            json.dumps(
                                dict(id=counter, method=method, params=params or {})
                            )
                        )
                        while True:
                            answer = json.loads(ws.recv(timeout=15))
                            if answer.get("method") == "Runtime.exceptionThrown":
                                errors.append(answer)
                            if answer.get("id") == counter:
                                assert "error" not in answer, answer
                                return answer.get("result", {})

                    def evaluate(expression):
                        result = call(
                            "Runtime.evaluate",
                            dict(
                                expression=expression,
                                returnByValue=True,
                                awaitPromise=True,
                            ),
                        )
                        assert "exceptionDetails" not in result, result
                        return result.get("result", {}).get("value")

                    def wait(expression, label):
                        deadline = time.monotonic() + 15
                        while time.monotonic() < deadline:
                            if evaluate(f"Boolean({expression})"):
                                results.append(label)
                                return
                            time.sleep(0.1)
                        raise AssertionError(
                            label + ": " + str(evaluate("document.body.innerText"))
                        )

                    def screenshot(name):
                        data = call(
                            "Page.captureScreenshot",
                            dict(format="png", captureBeyondViewport=True),
                        )["data"]
                        (args.output / name).write_bytes(base64.b64decode(data))

                    call("Runtime.enable")
                    call("Page.enable")
                    call(
                        "Emulation.setDeviceMetricsOverride",
                        dict(
                            width=1440, height=1100, deviceScaleFactor=1, mobile=False
                        ),
                    )
                    call("Page.navigate", dict(url=url))
                    wait(
                        "document.querySelector('#external-progress-unknown') && document.querySelector('[data-call=\"call-1\"]')",
                        "direct #agents loads Lia-only snapshot",
                    )
                    wait(
                        "document.querySelector('#monitor-connection').textContent.includes('实时已连接')",
                        "snapshot followed by live SSE",
                    )
                    screenshot("01-lia-only.png")
                    wait(
                        "document.querySelector('.camera-grid img')?.naturalWidth === 320 && document.querySelector('.camera-grid').innerText.includes('12.4')",
                        "cached observation image and per-camera source time displayed",
                    )
                    assert not evaluate(
                        "Boolean(document.querySelector('a[href$=\"/unavailable-record\"]'))"
                    )
                    fixture.add(
                        "synthetic-harness",
                        "task.status",
                        {"status": "completed"},
                        sequence=10,
                    )
                    fixture.add(
                        "synthetic-harness",
                        "task.progress",
                        {"stage": "已提交目标，等待机器人反馈"},
                        sequence=11,
                    )
                    fixture.add(
                        "second-harness",
                        "task.status",
                        {"status": "waiting"},
                        sequence=1,
                    )
                    fixture.add(
                        "synthetic-harness",
                        "task.status",
                        {"status": "running"},
                        sequence=2,
                    )
                    fixture.add(
                        "synthetic-harness",
                        "tool.started",
                        {"name": "robot_move_joints"},
                        tool_call_id="external-tool-1",
                    )
                    fixture.add(
                        "synthetic-harness",
                        "tool.completed",
                        {"result": {"accepted": True}},
                        tool_call_id="external-tool-1",
                        call_id="call-1",
                    )
                    fixture.add(
                        "lia",
                        "tool.completed",
                        {
                            "result": {
                                "state": "accepted",
                                "observation_url": "/evidence/observation",
                                "recording_id": "record-1",
                            },
                            "duration_s": 0.25,
                        },
                        call_id="call-1",
                        operation_id="op-1",
                        recording_id="record-1",
                    )
                    fixture.add(
                        "lia",
                        "tool.failed",
                        {
                            "name": "robot_plan",
                            "arguments": {"target": "unreachable"},
                            "result": {
                                "error": {
                                    "code": "unavailable",
                                    "message": "Synthetic planning backend unavailable",
                                }
                            },
                        },
                        call_id="call-error",
                    )
                    fixture.add(
                        "second-harness",
                        "future.unknown",
                        {"status": "completed"},
                        sequence=20,
                    )
                    wait(
                        "document.querySelectorAll('[data-source]').length === 2 && document.querySelectorAll('[data-call]').length === 2",
                        "two generic sources and late-linked call merge",
                    )
                    wait(
                        "document.querySelector('[data-source=\"synthetic-harness\"] .badge').textContent === 'completed' && document.querySelector('[data-source=\"second-harness\"] .badge').textContent === 'waiting'",
                        "out-of-order and unknown events preserve source states",
                    )
                    assert evaluate(
                        "document.querySelector('.session-phase').textContent === 'moving' && document.querySelector('.stop-confirmed').textContent === '未确认'"
                    )
                    results.append(
                        "agent completion does not overwrite robot motion or stop confirmation"
                    )
                    evaluate(
                        "document.querySelectorAll('.call > summary').forEach(item => item.click()); document.querySelectorAll('.call details').forEach(item => item.open = true)"
                    )
                    wait(
                        "document.body.innerText.includes('joint_1') && document.body.innerText.includes('Synthetic planning backend unavailable') && document.querySelector('.call a[href$=\"/evidence/observation\"]')",
                        "expanded arguments results errors and observation/record links",
                    )
                    screenshot("02-sources-and-call-details.png")
                    fixture.sources[1]["last_received_at"] = time.time() - 60
                    wait(
                        "document.querySelector('[data-source=\"second-harness\"]')?.innerText.includes('陈旧')",
                        "source staleness is visible",
                    )
                    fixture.offline = True
                    wait(
                        "document.querySelector('#monitor-error') && document.querySelector('#monitor-connection').textContent.includes('中断')",
                        "disconnect preserves last snapshot and marks stale",
                    )
                    screenshot("03-disconnected.png")
                    for index in range(5):
                        fixture.add(
                            "lia",
                            "operation.feedback",
                            {"feedback": {"joint_1": index / 10}},
                            call_id="call-1",
                            operation_id="op-1",
                        )
                    fixture.offline = False
                    wait(
                        f"document.querySelector('[data-event=\"{len(fixture.events)}\"]') && document.querySelector('#monitor-connection').textContent.includes('实时已连接')",
                        "disconnect recovery drains paginated events",
                    )
                    assert (
                        len(
                            [
                                request
                                for request in fixture.requests
                                if request["path"].startswith("/api/monitor/events?")
                            ]
                        )
                        >= 3
                    )
                    fixture.gap = True
                    wait(
                        "document.querySelector('#monitor-gap')?.innerText.includes('缺口')",
                        "cursor gap is explicit and triggers snapshot rebuild",
                    )
                    old_epoch = fixture.epoch
                    fixture.epoch = "synthetic-epoch-2"
                    wait(
                        "document.querySelector('.monitor-meta').innerText.includes('synthetic-epoch-2')",
                        "server epoch change rebuilds state",
                    )
                    screenshot("04-gap-recovery.png")
                    call("Page.reload")
                    wait(
                        "document.querySelectorAll('[data-source]').length === 2 && document.querySelectorAll('[data-call]').length === 2 && document.querySelector('.monitor-meta').innerText.includes('synthetic-epoch-2')",
                        "page refresh reconstructs sources calls sessions and epoch",
                    )
                    assert evaluate(
                        "document.querySelector('#nav-console').getAttribute('href') === '#console'"
                    )
                    api_requests = [
                        request
                        for request in fixture.requests
                        if request["path"].startswith("/api/")
                    ]
                    assert all(
                        request["method"] == "GET"
                        and request["path"].startswith("/api/monitor/")
                        for request in api_requests
                    ), api_requests
                    results.append(
                        "no bootstrap execution MCP control renew or mutation requests"
                    )
                    call(
                        "Emulation.setDeviceMetricsOverride",
                        dict(width=760, height=1000, deviceScaleFactor=1, mobile=False),
                    )
                    screenshot("05-narrow-layout.png")
                    fixture.sessions[0].update(phase="closed", stop_confirmed=True)
                    wait(
                        "document.querySelector('.session-phase').textContent === '已关闭' && document.querySelector('.stop-confirmed').textContent === '已确认'",
                        "snapshot-only session change refreshes without new events",
                    )
                    fixture.observation_failed = True
                    wait(
                        "document.querySelector('[data-session]').innerText.includes('观测缓存不可用')",
                        "observation cache failure is explicit and does not clear monitor state",
                    )
                    fixture.experiments = True
                    evaluate("document.querySelector('#nav-console').click()")
                    wait(
                        "document.querySelector('#experiment-name')?.textContent === 'read-only navigation fixture'",
                        "original experiment page remains accessible without executing it",
                    )
                    evaluate("document.querySelector('#nav-agents').click()")
                    wait(
                        "document.querySelector('#monitor-connection')?.textContent.includes('实时已连接')",
                        "navigation back to agents resumes monitor",
                    )
                    checkpoint = len(fixture.requests)
                    time.sleep(2)
                    assert all(
                        not request["path"].startswith(
                            ("/api/bootstrap", "/api/execution", "/api/runs")
                        )
                        for request in fixture.requests[checkpoint:]
                    )
                    assert all(
                        request["method"] == "GET" for request in fixture.requests
                    )
                    results.append(
                        "experiment polling stops on return to agents; all requests remain read-only"
                    )
                    assert not errors, errors
                    results.append("no browser runtime exceptions")
                    (args.output / "report.json").write_text(
                        json.dumps(
                            dict(
                                scope="Isolated synthetic monitor service only; no real Agnes, Isaac, robot, or experiment acceptance",
                                passed=results,
                                requests=fixture.requests,
                                runtime_errors=errors,
                                epoch_before_restart=old_epoch,
                            ),
                            ensure_ascii=False,
                            indent=2,
                        )
                    )
                    print(
                        json.dumps(
                            dict(
                                passed=len(results),
                                report=str(args.output / "report.json"),
                            ),
                            ensure_ascii=False,
                        )
                    )
            finally:
                process.terminate()
                process.wait(timeout=10)
                server.shutdown()


if __name__ == "__main__":
    main()

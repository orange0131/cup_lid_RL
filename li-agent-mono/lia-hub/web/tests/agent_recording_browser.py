"""Load an existing RRD in isolated Chrome without robot or experiment services."""

import argparse
import base64
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from urllib.request import urlopen

from websockets.sync.client import connect
from agent_monitor_browser import Fixture


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rrd", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = args.rrd.read_bytes()
    record_id = json.loads(args.rrd.with_name("run.json").read_text())["id"]
    route = "#agent-recording/" + record_id
    artifact = f"/api/monitor/recordings/{record_id}/records.rrd"
    fixture = Fixture()
    fixture.sessions = []
    fixture.recording = dict(
        recording_id=record_id,
        state="closed",
        durable_complete=True,
        artifacts=[
            dict(name="records.rrd", url=artifact, available=True, viewer_url=route),
            dict(
                url=artifact, available=False, viewer_url="#agent-recording/unavailable"
            ),
            dict(
                url=artifact,
                available=True,
                viewer_url="https://example.com/#agent-recording/evil",
            ),
        ],
    )
    fixture.delay = 0
    fixture.wasm_started = threading.Event()
    fixture.wasm_gate = threading.Event()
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
            if self.path.endswith(".wasm"):
                fixture.wasm_started.set()
                fixture.wasm_gate.wait(15)
            if not self.path.startswith("/api/"):
                return super().do_GET()
            if self.path == artifact or "/recordings/slow/" in self.path:
                time.sleep(fixture.delay)
                payload, content_type = data, "application/octet-stream"
            elif "/recordings/invalid/" in self.path:
                payload, content_type = (
                    b"not a rerun recording",
                    "application/octet-stream",
                )
            elif "/recordings/" in self.path:
                self.send_error(403 if "/forbidden/" in self.path else 404)
                return
            elif self.path == "/api/monitor/snapshot":
                payload, content_type = (
                    json.dumps(fixture.snapshot()).encode(),
                    "application/json",
                )
            elif self.path.startswith("/api/monitor/stream"):
                payload = (
                    "event: update\ndata: "
                    + json.dumps(fixture.page(len(fixture.events), fixture.epoch))
                    + "\n\n"
                ).encode()
                content_type = "text/event-stream"
            elif self.path.startswith("/api/monitor/events"):
                payload, content_type = (
                    json.dumps(
                        fixture.page(len(fixture.events), fixture.epoch)
                    ).encode(),
                    "application/json",
                )
            elif fixture.experiments:
                if self.path == "/api/bootstrap":
                    value = dict(
                        experiment="read-only fixture",
                        config={},
                        token="",
                        root="fixture",
                    )
                elif self.path == "/api/execution":
                    value = dict(phase="idle")
                elif self.path.endswith("/visualization"):
                    value = dict(
                        state="recorded",
                        source_url=f"http://127.0.0.1:{server.server_port}{artifact}",
                    )
                else:
                    value = dict(items=[], total=0)
                payload, content_type = json.dumps(value).encode(), "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{server.server_port}/"
    url = base_url + route
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise RuntimeError("Chrome or Chromium is required")
    results, errors, console_errors = [], [], []
    with tempfile.TemporaryDirectory(prefix="lia-recording-browser-") as directory:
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
                start_new_session=True,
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
                            if (
                                answer.get("method") == "Runtime.consoleAPICalled"
                                and answer["params"]["type"] == "error"
                            ):
                                console_errors.append(answer["params"])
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
                        deadline = time.monotonic() + 45
                        while time.monotonic() < deadline:
                            if evaluate(f"Boolean({expression})"):
                                results.append(label)
                                return
                            time.sleep(0.1)
                        screenshot("failure.png")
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
                    assert fixture.wasm_started.wait(15), (
                        "viewer startup must reach WASM request"
                    )
                    evaluate("location.hash = '#agents'")
                    wait(
                        "document.querySelector('#agents')", "leave during WASM startup"
                    )
                    fixture.wasm_gate.set()
                    time.sleep(3)
                    wait(
                        "!document.querySelector('canvas')",
                        "late startup leaves no detached viewer on agents",
                    )
                    wait(
                        "document.querySelector('a[href=\"" + route + "\"]')",
                        "available artifact has same-tab replay link",
                    )
                    assert not evaluate(
                        "Boolean(document.querySelector('a[href*=unavailable], a[href*=evil]'))"
                    )
                    evaluate(
                        "document.querySelector('a[href=\"" + route + "\"]').click()"
                    )
                    wait(
                        "document.querySelector('#agent-recording-viewer')?.dataset.timeEnd",
                        "actual Rerun decodes recording and timeline range",
                    )
                    evidence = evaluate(
                        "({...document.querySelector('#agent-recording-viewer').dataset})"
                    )
                    assert evidence["recordingId"] == record_id, evidence
                    assert float(evidence["timeEnd"]) > float(evidence["timeStart"]), (
                        evidence
                    )
                    wait(
                        "document.querySelector('#agent-recording-stamp').textContent.includes('已加载')",
                        "artifact load status completes",
                    )
                    time.sleep(2)
                    assert not console_errors, console_errors
                    screenshot("01-real-rrd.png")
                    evaluate("document.querySelector('#agent-recording-back').click()")
                    wait(
                        "document.querySelector('#agents') && !document.querySelector('canvas')",
                        "return from loaded recording to agents",
                    )
                    fixture.delay = 2
                    evaluate("location.hash = '#agent-recording/slow'")
                    wait(
                        "document.querySelector('#agent-recording-stamp')?.textContent.includes('正在加载')",
                        "slow artifact displays loading",
                    )
                    evaluate("location.hash = '#agents'")
                    time.sleep(3)
                    wait(
                        "document.querySelector('#agents') && !document.querySelector('canvas')",
                        "aborted download cannot remount viewer",
                    )
                    fixture.delay = 0
                    for identifier, status in [
                        ("missing", "404"),
                        ("forbidden", "403"),
                        ("invalid", "Rerun"),
                    ]:
                        evaluate(
                            "location.hash = '#agent-recording/" + identifier + "'"
                        )
                        wait(
                            "document.querySelector('#agent-recording-error')?.textContent.includes('"
                            + status
                            + "')",
                            identifier + " recording error is visible",
                        )
                    screenshot("02-invalid-recording.png")
                    call("Page.navigate", dict(url=url))
                    wait(
                        "document.querySelector('#agent-recording-viewer')?.dataset.timeEnd",
                        "direct artifact deep link loads without monitor snapshot",
                    )
                    assert not any(
                        item["path"].startswith(
                            ("/api/bootstrap", "/api/execution", "/api/runs")
                        )
                        for item in fixture.requests
                    )
                    results.append(
                        "all standalone and monitor navigation avoids experiment APIs"
                    )
                    fixture.experiments = True
                    evaluate("location.hash = '#rerun/" + record_id + "'")
                    wait(
                        "document.querySelector('#rerun-viewer')?.dataset.timeEnd",
                        "existing experiment Rerun route still loads real RRD",
                    )
                    screenshot("03-experiment-rerun.png")
                    evaluate("location.hash = '" + route + "'")
                    wait(
                        "document.querySelector('#agent-recording-viewer')?.dataset.timeEnd",
                        "experiment to agent recording navigation",
                    )
                    checkpoint = len(fixture.requests)
                    time.sleep(2)
                    assert not any(
                        item["path"].startswith(
                            ("/api/bootstrap", "/api/execution", "/api/runs")
                        )
                        for item in fixture.requests[checkpoint:]
                    )
                    assert all(item["method"] == "GET" for item in fixture.requests)
                    results.append(
                        "experiment polling stops on agent recording; all requests GET"
                    )
                    assert not errors, errors
                    results.append("no browser runtime exceptions")
                    (args.output / "report.json").write_text(
                        json.dumps(
                            dict(
                                passed=results,
                                rrd=str(args.rrd),
                                sha256=hashlib.sha256(data).hexdigest(),
                                bytes=len(data),
                                evidence=evidence,
                                requests=fixture.requests,
                                runtime_errors=errors,
                            ),
                            indent=2,
                        )
                    )
                    print(json.dumps(dict(passed=len(results), evidence=evidence)))
            finally:
                fixture.wasm_gate.set()
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                finally:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                server.shutdown()


if __name__ == "__main__":
    main()

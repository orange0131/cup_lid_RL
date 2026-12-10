"""Exercise the frontend in a fresh headless Chrome via its debugging API."""

import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
from urllib.request import urlopen

from websockets.sync.client import connect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--review-run", help="also inspect a run with generated Rerun playback"
    )
    parser.add_argument(
        "--observe-only",
        action="store_true",
        help="inspect the current live run without operating the experiment",
    )
    parser.add_argument(
        "--history-only",
        action="store_true",
        help="inspect --review-run without operating the experiment",
    )
    parser.add_argument(
        "--config-file",
        type=Path,
        help="experiment config for Setup/Run/Stop acceptance; defaults to mock_hold",
    )
    parser.add_argument(
        "--navigation-only",
        action="store_true",
        help="check viewer startup cancellation and API errors without operating the experiment",
    )
    args = parser.parse_args()
    if args.history_only and not args.review_run:
        parser.error("--history-only requires --review-run")
    initial_url = (
        args.url.split("#", 1)[0] + "#run/" + args.review_run
        if args.history_only
        else args.url
    )
    args.output.mkdir(parents=True, exist_ok=True)
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise RuntimeError("Chrome or Chromium is required")
    with tempfile.TemporaryDirectory(prefix="lia-browser-") as directory:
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
                    initial_url,
                ],
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
            try:
                port_file = Path(directory) / "DevToolsActivePort"
                deadline = time.monotonic() + 10
                while not port_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                port = int(port_file.read_text().splitlines()[0])
                with urlopen(f"http://127.0.0.1:{port}/json/list") as response:
                    pages = json.load(response)
                page = next(page for page in pages if page["type"] == "page")
                with connect(page["webSocketDebuggerUrl"], max_size=16 * 1024**2) as ws:
                    counter, errors, messages = 0, [], []

                    def call(method, params=None):
                        nonlocal counter
                        counter += 1
                        ws.send(
                            json.dumps(
                                {
                                    "id": counter,
                                    "method": method,
                                    "params": params or {},
                                }
                            )
                        )
                        while True:
                            try:
                                result = json.loads(ws.recv(timeout=10))
                            except TimeoutError:
                                (args.output / "messages.json").write_text(
                                    json.dumps(messages, indent=2)
                                )
                                (args.output / "errors.json").write_text(
                                    json.dumps(errors, indent=2)
                                )
                                raise
                            if result.get("method") == "Runtime.exceptionThrown":
                                errors.append(result["params"])
                            if result.get("method") in (
                                "Runtime.consoleAPICalled",
                                "Network.loadingFailed",
                            ):
                                params = result.get("params", {})
                                messages.append(
                                    {
                                        "method": result["method"],
                                        "type": params.get("type"),
                                        "args": [
                                            {
                                                "value": str(
                                                    arg.get(
                                                        "value",
                                                        arg.get("description", ""),
                                                    )
                                                )[:1000]
                                            }
                                            for arg in params.get("args", [])
                                        ],
                                        "errorText": params.get("errorText"),
                                    }
                                )
                                if len(messages) > 500:
                                    del messages[:100]
                            if result.get("id") == counter:
                                if "error" in result:
                                    raise AssertionError(result)
                                return result.get("result", {})

                    def evaluate(expression):
                        result = call(
                            "Runtime.evaluate",
                            {
                                "expression": expression,
                                "returnByValue": True,
                                "awaitPromise": True,
                            },
                        )
                        if "exceptionDetails" in result:
                            raise AssertionError(result)
                        return result["result"].get("value")

                    def fill(identifier, value):
                        evaluate(
                            "(() => { const input = document.getElementById("
                            + json.dumps(identifier)
                            + "); input.value = "
                            + json.dumps(value)
                            + "; input.dispatchEvent(new Event('input', {bubbles:true})); })()"
                        )

                    def key(value):
                        call(
                            "Input.dispatchKeyEvent", {"type": "keyDown", "key": value}
                        )
                        call("Input.dispatchKeyEvent", {"type": "keyUp", "key": value})

                    def wait(expression):
                        deadline = time.monotonic() + 40
                        while time.monotonic() < deadline:
                            try:
                                if evaluate(expression):
                                    return
                            except AssertionError as error:
                                if "Inspected target navigated or closed" not in str(
                                    error
                                ) and "Cannot find context" not in str(error):
                                    raise
                            time.sleep(0.1)
                        screenshot("failure.png")
                        (args.output / "errors.json").write_text(
                            json.dumps(errors, indent=2)
                        )
                        (args.output / "messages.json").write_text(
                            json.dumps(messages, indent=2)
                        )
                        raise AssertionError(
                            f"Browser condition timed out: {expression}; page={evaluate('document.body.innerText')}"
                        )

                    def screenshot(name):
                        data = call(
                            "Page.captureScreenshot",
                            {"format": "png", "captureBeyondViewport": True},
                        )["data"]
                        (args.output / name).write_bytes(base64.b64decode(data))

                    def reload():
                        evaluate("window.__beforeReload = true")
                        call("Page.reload")
                        wait(
                            "!window.__beforeReload && document.readyState === 'complete'"
                        )

                    call("Runtime.enable")
                    call("Page.enable")
                    call("Network.enable")
                    call(
                        "Emulation.setDeviceMetricsOverride",
                        {
                            "width": 1440,
                            "height": 1100,
                            "deviceScaleFactor": 1,
                            "mobile": False,
                        },
                    )
                    if args.navigation_only:
                        wait("document.getElementById('nav-rerun') !== null")
                        for attempt in range(5):
                            evaluate("location.hash='rerun'")
                            wait(
                                "document.querySelector('#rerun-viewer canvas') !== null"
                            )
                            evaluate("location.hash='history'")
                            wait("document.getElementById('run-count') !== null")
                        evaluate("location.hash='rerun/missing-run'")
                        wait("document.querySelector('.sidebar-error') !== null")
                        assert evaluate(
                            "document.querySelector('main').children.length === 1"
                        )
                        screenshot("missing-run.png")
                        evaluate("location.hash='history'")
                        wait("document.getElementById('run-count') !== null")
                        assert evaluate("document.getElementById('error').hidden")
                        assert not errors, errors
                        (args.output / "report.json").write_text(
                            json.dumps(
                                {
                                    "checks": [
                                        "five navigations during viewer startup",
                                        "missing run API error",
                                        "error recovery",
                                    ],
                                    "errors": errors,
                                },
                                indent=2,
                            )
                        )
                        ws.send(
                            json.dumps({"id": counter + 1, "method": "Browser.close"})
                        )
                        print(
                            "Browser: viewer startup cancellation, missing run and navigation recovery passed."
                        )
                        return
                    if args.history_only:
                        wait(
                            "document.getElementById('history-viewer')?.dataset.recordingId === "
                            + json.dumps(args.review_run)
                        )
                        wait(
                            "Number(document.getElementById('history-viewer')?.dataset.timeEnd)>0"
                        )
                        fill("review-event-filter", "stop")
                        evaluate("document.getElementById('review-filter').click()")
                        wait(
                            "document.querySelectorAll('#review-events details').length === 1"
                        )
                        sequence = evaluate(
                            "Number(document.querySelector('#review-events summary').textContent.match(/#(\\d+)/)[1])"
                        )
                        evaluate(
                            "document.querySelector('#review-events .event-jump').click()"
                        )
                        wait(
                            "Number(document.getElementById('history-viewer')?.dataset.time) === "
                            + str(sequence)
                        )
                        evaluate("new Promise(resolve => setTimeout(resolve, 20000))")
                        screenshot("history-stop.png")
                        assert evaluate("document.getElementById('error').hidden")
                        reload()
                        wait(
                            "Number(document.getElementById('history-viewer')?.dataset.timeEnd)>0"
                        )
                        fill("review-event-filter", "stop")
                        evaluate("document.getElementById('review-filter').click()")
                        wait(
                            "document.querySelectorAll('#review-events details').length === 1"
                        )
                        evaluate(
                            "document.querySelector('#review-events .event-jump').click()"
                        )
                        wait(
                            "Number(document.getElementById('history-viewer')?.dataset.time) === "
                            + str(sequence)
                        )
                        evaluate("new Promise(resolve => setTimeout(resolve, 20000))")
                        assert evaluate("document.getElementById('error').hidden")
                        assert not errors, errors
                        screenshot("history-reloaded.png")
                        ws.send(
                            json.dumps({"id": counter + 1, "method": "Browser.close"})
                        )
                        print(
                            "Browser: native history loaded, stop event selected and reload passed without operating the experiment."
                        )
                        return
                    if args.observe_only:
                        wait(
                            "document.getElementById('live')?.dataset.recordingId && Number(document.getElementById('live').dataset.timeEnd)>0"
                        )
                        screenshot("live.png")
                        recording_id = evaluate(
                            "document.getElementById('live').dataset.recordingId"
                        )
                        reload()
                        wait(
                            "document.getElementById('live')?.dataset.recordingId === "
                            + json.dumps(recording_id)
                        )
                        wait(
                            "Number(document.getElementById('live').dataset.timeEnd)>0"
                        )
                        screenshot("live-reloaded.png")
                        assert not errors, errors
                        ws.send(
                            json.dumps({"id": counter + 1, "method": "Browser.close"})
                        )
                        print(
                            "Browser: live recording loaded and reconnected without operating the experiment."
                        )
                        return
                    wait(
                        "document.getElementById('setup') && !document.getElementById('setup').disabled"
                    )
                    evaluate("document.getElementById('config-toggle').focus()")
                    key("Enter")
                    wait(
                        "document.getElementById('config-toggle').getAttribute('aria-expanded') === 'false'"
                    )
                    key("Enter")
                    wait(
                        "document.getElementById('config-toggle').getAttribute('aria-expanded') === 'true'"
                    )
                    fill("config", "{invalid")
                    evaluate("document.getElementById('setup').click()")
                    wait("!document.getElementById('error').hidden")
                    assert evaluate(
                        "document.getElementById('phase').textContent === '未开始' || !document.getElementById('setup').disabled"
                    )
                    screenshot("invalid-config.png")
                    fill(
                        "config",
                        args.config_file.read_text()
                        if args.config_file
                        else json.dumps({"steps": 1200, "interval": 0.1}),
                    )
                    evaluate("document.getElementById('setup').click()")
                    wait("!document.getElementById('start').disabled")
                    evaluate("document.getElementById('start').click()")
                    wait(
                        "document.getElementById('live').dataset.recordingId && Number(document.getElementById('live').dataset.time)>0"
                    )
                    screenshot("console.png")
                    live_id = evaluate(
                        "document.getElementById('live').dataset.recordingId"
                    )
                    reload()
                    wait(
                        "document.getElementById('live')?.dataset.recordingId === "
                        + json.dumps(live_id)
                    )
                    wait("Number(document.getElementById('live').dataset.timeEnd)>0")
                    screenshot("live-reloaded.png")
                    evaluate("document.getElementById('nav-rerun').click()")
                    wait(
                        "document.getElementById('rerun-viewer')?.dataset.recordingId === "
                        + json.dumps(live_id)
                    )
                    assert evaluate(
                        "document.querySelector('main').children.length === 1 && document.querySelector('main').firstElementChild.id === 'rerun-viewer'"
                    )
                    wait(
                        "Number(document.getElementById('rerun-viewer').dataset.timeEnd)>0"
                    )
                    screenshot("rerun-live.png")
                    reload()
                    wait(
                        "Number(document.getElementById('rerun-viewer')?.dataset.timeEnd)>0"
                    )
                    evaluate("document.getElementById('nav-console').click()")
                    wait(
                        "document.getElementById('stop') && !document.getElementById('stop').disabled"
                    )
                    call(
                        "Emulation.setDeviceMetricsOverride",
                        {
                            "width": 390,
                            "height": 844,
                            "deviceScaleFactor": 1,
                            "mobile": True,
                        },
                    )
                    assert evaluate("document.documentElement.scrollWidth <= 390"), (
                        "mobile layout overflows"
                    )
                    screenshot("mobile.png")
                    evaluate("document.getElementById('stop').click()")
                    wait("document.getElementById('phase').textContent === '已取消'")
                    call(
                        "Emulation.setDeviceMetricsOverride",
                        {
                            "width": 1440,
                            "height": 1100,
                            "deviceScaleFactor": 1,
                            "mobile": False,
                        },
                    )
                    evaluate("location.hash='history'")
                    wait(
                        "document.querySelectorAll('#history-table tbody tr').length >= 1"
                    )
                    evaluate("document.getElementById('filter-state').focus()")
                    key("Enter")
                    wait("document.querySelector('[role=option]') !== null")
                    key("End")
                    key("Enter")
                    wait(
                        "document.getElementById('filter-state').textContent.includes('状态未知')"
                    )
                    wait(
                        "document.getElementById('run-count').textContent === '0 次运行'"
                    )
                    assert evaluate("document.activeElement.id === 'filter-state'")
                    key("Enter")
                    key("Home")
                    key("Enter")
                    wait(
                        "document.getElementById('filter-state').textContent.includes('全部结果')"
                    )
                    wait("document.querySelector('#history-table .run-link') !== null")
                    screenshot("history.png")
                    evaluate(
                        "document.querySelector('#history-table .run-link').focus()"
                    )
                    key("Enter")
                    wait(
                        "document.getElementById('download') && !document.getElementById('download').hidden && Number(document.getElementById('history-viewer')?.dataset.timeEnd)>0"
                    )
                    wait(
                        "document.querySelectorAll('#review-events .event-jump').length > 1"
                    )
                    evaluate(
                        "document.querySelectorAll('#review-events .event-jump')[1].click()"
                    )
                    wait(
                        "Number(document.getElementById('history-viewer')?.dataset.time) === 1"
                    )
                    evaluate("new Promise(resolve => setTimeout(resolve, 1500))")
                    screenshot("detail.png")
                    reload()
                    wait(
                        "Number(document.getElementById('history-viewer')?.dataset.timeEnd)>0"
                    )
                    assert evaluate("document.getElementById('error').hidden")
                    assert not errors, errors
                    evaluate("document.getElementById('detail-rerun').click()")
                    wait(
                        "Number(document.getElementById('rerun-viewer')?.dataset.timeEnd)>0"
                    )
                    assert evaluate(
                        "document.querySelector('main').children.length === 1"
                    )
                    screenshot("rerun-history.png")
                    reload()
                    wait(
                        "document.getElementById('rerun-viewer')?.dataset.recordingId === "
                        + json.dumps(live_id)
                    )
                    (args.output / "report.json").write_text(
                        json.dumps(
                            {
                                "run_id": live_id,
                                "config_file": str(args.config_file)
                                if args.config_file
                                else None,
                                "errors": errors,
                                "checks": [
                                    "invalid config",
                                    "keyboard collapsible/select/run link",
                                    "setup/run/stop",
                                    "live reload",
                                    "rerun-only route and reload",
                                    "mobile layout",
                                    "history/event seek",
                                    "historical rerun reload",
                                ],
                            },
                            indent=2,
                        )
                    )
                    if args.review_run:
                        evaluate(
                            "location.hash=" + json.dumps("run/" + args.review_run)
                        )
                        wait(
                            "document.getElementById('history-viewer')?.dataset.recordingId === "
                            + json.dumps(args.review_run)
                        )
                        wait(
                            "document.querySelectorAll('#review-events .event-jump').length > 0"
                        )
                        assert evaluate(
                            "document.querySelectorAll('#review-artifacts a').length >= 2"
                        )
                        sequence = evaluate(
                            "Number(document.querySelector('#review-events summary').textContent.match(/#(\\d+)/)[1])"
                        )
                        evaluate(
                            "document.querySelector('#review-events .event-jump').click()"
                        )
                        wait(
                            "Number(document.getElementById('history-viewer')?.dataset.time) === "
                            + str(sequence)
                        )
                        fill("review-event-filter", "stop")
                        evaluate("document.getElementById('review-filter').click()")
                        wait(
                            "document.querySelectorAll('#review-events details').length === 1"
                        )
                        assert evaluate(
                            "document.getElementById('review-events').textContent.includes('stop')"
                        )
                        screenshot("review.png")
                        assert evaluate("document.getElementById('error').hidden")
                        assert not errors, errors
                    ws.send(json.dumps({"id": counter + 1, "method": "Browser.close"}))
                    print(
                        "Browser: Setup → Run → multimodal preview → Stop → history → detail → reload passed; desktop/mobile screenshots saved."
                    )
            finally:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                finally:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    main()

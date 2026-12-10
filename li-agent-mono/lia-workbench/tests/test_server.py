import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import lia_workbench as wb
from lia_workbench.server import WorkbenchServer


@pytest.fixture
def web_dir(tmp_path):
    directory = tmp_path / "web"
    directory.mkdir()
    (directory / "index.html").write_text("<title>Workbench</title>")
    (directory / "app.js").write_text("fetch('/api/runs')")
    (directory / "style.css").write_text("body { color: black; }")
    return directory


def request(server, path, body=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Workbench-Token"] = token
    data = None if body is None else json.dumps(body).encode()
    with urlopen(
        Request(server.url + path, data=data, headers=headers), timeout=5
    ) as response:
        return response.headers.get_content_type(), response.read()


def test_mounted_frontend_and_external_history_survive_server_restart(
    tmp_path, web_dir
):
    run = wb.init(dir=tmp_path, project="external")
    wb.log({"score": 0.8})
    wb.finish()
    for _ in range(2):
        with WorkbenchServer(tmp_path, port=0, web_dir=web_dir) as server:
            content_type, page = request(server, "/")
            assert content_type == "text/html" and b"Workbench" in page
            _, raw = request(server, "/api/runs")
            assert json.loads(raw)["items"][0]["id"] == run.id
            _, raw = request(server, f"/api/runs/{run.id}/records")
            assert json.loads(raw)["items"][0]["data"]["score"] == 0.8
            _, raw = request(server, f"/api/runs/{run.id}/download")
            assert raw == run.path.read_bytes()


def test_mutations_need_local_token_and_cannot_select_arbitrary_source(tmp_path):
    with WorkbenchServer(tmp_path, experiment="mock_hold", port=0) as server:
        with pytest.raises(HTTPError) as error:
            request(server, "/api/execution/setup", {})
        assert error.value.code == 403
        _, raw = request(server, "/api/bootstrap")
        token = json.loads(raw)["token"]
        with pytest.raises(HTTPError) as error:
            request(
                server, "/api/execution/setup", {"experiment": "/tmp/evil.py"}, token
            )
        assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            request(server, "/api/runs/../../etc/passwd")
        assert error.value.code == 404


def test_http_setup_run_cancel_and_history(tmp_path, web_dir):
    import time

    with WorkbenchServer(
        tmp_path,
        experiment="mock_hold",
        config={"steps": 100, "interval": 0.03},
        port=0,
        web_dir=web_dir,
    ) as server:
        _, raw = request(server, "/api/bootstrap")
        token = json.loads(raw)["token"]
        request(server, "/api/execution/setup", {}, token)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, raw = request(server, "/api/execution")
            status = json.loads(raw)
            if status["phase"] == "ready":
                break
            time.sleep(0.02)
        assert status["phase"] == "ready"
        request(server, "/api/execution/start", {}, token)
        time.sleep(0.15)
        request(server, "/api/execution/stop", {}, token)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, raw = request(server, "/api/execution")
            status = json.loads(raw)
            if status["phase"] in ("cancelled", "failed", "lost"):
                break
            time.sleep(0.02)
        assert status["phase"] == "cancelled" and status["cleanup_complete"]
        _, raw = request(server, f"/api/runs/{status['run_id']}/records")
        assert json.loads(raw)["items"][0]["data"]["event"] == "step"
        for path in ("/app.js", "/style.css"):
            assert request(server, path)[1]


def test_loopback_host_and_single_server_ownership(tmp_path):
    with WorkbenchServer(tmp_path, port=0) as server:
        with pytest.raises(BlockingIOError):
            WorkbenchServer(tmp_path, port=0)
        with pytest.raises(HTTPError) as error:
            urlopen(
                Request(
                    server.url + "/api/bootstrap", headers={"Host": "attacker.example"}
                )
            )
        assert error.value.code == 403
    with pytest.raises(ValueError, match="localhost"):
        WorkbenchServer(tmp_path, host="0.0.0.0")


def test_api_runs_without_frontend(tmp_path):
    with WorkbenchServer(tmp_path, port=0) as server:
        assert json.loads(request(server, "/api/runs")[1]) == {"items": [], "total": 0}
        for path in ("/", "/app.js"):
            with pytest.raises(HTTPError) as error:
                request(server, path)
            assert error.value.code == 404


def test_static_mount_is_confined_and_cannot_shadow_api(tmp_path, web_dir):
    outside = tmp_path / "private.txt"
    outside.write_text("private")
    (web_dir / "leak.txt").symlink_to(outside)
    (web_dir / "api").mkdir()
    (web_dir / "api" / "missing").write_text("not an API response")
    (web_dir / "assets").mkdir()
    (web_dir / "assets" / "config.json").write_text('{"title": "Workbench"}')
    with WorkbenchServer(tmp_path / "runs", port=0, web_dir=web_dir) as server:
        assert json.loads(request(server, "/assets/config.json")[1]) == {
            "title": "Workbench"
        }
        for path in (
            "/../private.txt",
            "/%2e%2e/private.txt",
            "/leak.txt",
            "/api/missing",
        ):
            with pytest.raises(HTTPError) as error:
                request(server, path)
            assert error.value.code == 404
    with pytest.raises(ValueError, match="web_dir"):
        WorkbenchServer(tmp_path, web_dir=tmp_path / "missing")


def test_review_events_artifacts_and_video_ranges(tmp_path):
    import numpy as np
    from lia_workbench.review import build_review

    run = wb.init(dir=tmp_path, review=False)
    wb.log(
        {
            "event": "step",
            "action": np.array([0.5]),
            "observation": {
                "images": {"cam0": np.zeros((16, 16, 3), np.uint8)},
                "image_times": {"cam0": 1.0},
                "state_time": 1.0,
                "state": {"joint_pos": np.array([0.4])},
                "extra": {"clock_id": "sim"},
            },
        }
    )
    wb.finish()
    build_review(run.dir, videos=True)
    with WorkbenchServer(tmp_path, port=0) as server:
        base = f"/api/runs/{run.id}"
        _, raw = request(server, base + "/review")
        assert json.loads(raw)["summary"]["counts"]["steps"] == 1
        _, raw = request(server, base + "/events?event=step")
        assert json.loads(raw)["items"][0]["sequence"] == 0
        _, raw = request(server, base + "/series?field=action/0")
        assert json.loads(raw)["points"][0]["value"] == 0.5
        url = server.url + base + "/artifacts/videos/cam0.mp4"
        with urlopen(Request(url, headers={"Range": "bytes=0-15"})) as response:
            assert response.status == 206
            assert len(response.read()) == 16
            assert response.headers["Content-Range"].startswith("bytes 0-15/")
        with pytest.raises(HTTPError) as error:
            urlopen(Request(url, headers={"Range": "bytes=99999999-"}))
        assert error.value.code == 416
        with pytest.raises(HTTPError):
            request(server, base + "/artifacts/../../run.json")


def test_visualization_exposes_bounded_live_and_on_demand_history(tmp_path):
    from lia_workbench.review import build_review

    run = wb.init(dir=tmp_path, review=False)
    with WorkbenchServer(tmp_path, port=0) as server:
        try:
            base = f"/api/runs/{run.id}"
            live = json.loads(request(server, base + "/visualization")[1])
            assert live["state"] == "streaming"
            assert live["source_url"].startswith("rerun+http://127.0.0.1:")
            assert live["complete_history"] is False
            wb.log({"event": "stage_started", "stage": "hold"})
            wb.log({"event": "step", "state": {"joint_pos": [0.1]}})
        finally:
            wb.finish()
        history = json.loads(request(server, base + "/visualization")[1])
        assert history["state"] == "recorded" and history["complete_history"] is True
        assert "/dataset/" in history["source_url"] and run.id in history["source_url"]
        assert history["timeline"] == "sequence"
        build_review(run.dir)
        assert not (run.dir / "review/view.rrd").exists()
        with urlopen(
            Request(server.url + base + "/download", headers={"Range": "bytes=0-15"})
        ) as response:
            assert response.status == 206 and response.read().startswith(b"RRF2")

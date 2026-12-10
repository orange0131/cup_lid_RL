"""Run the official rollout CLI and demo websocket policy in the isolated runtime.

This is a diagnostic alongside the Inspect integration. It checks actual native
episode/video output; the upstream zero-action demo is not a trained model.
"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from lia_workbench.record.media import inspect_video
from lia_robodojo.client import stop_process_group
from lia_robodojo.configuration import RunConfig
from lia_robodojo.runtime import source_identity
from lia_robodojo.results import normalize_native
from lia_robodojo.runtime import check_source_profile, worker_environment
from lia_workbench.record.storage import atomic_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="data/benchmarks/robodojo/hold-isaac61.yaml")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
config = RunConfig.load(args.config).resolved()
if config.synthetic:
    parser.error("the official smoke requires a real native runtime")
directory = args.output.resolve()
directory.mkdir(parents=True, exist_ok=False)
source = Path(config.source_root)
identity = source_identity(source)
check_source_profile(config.runtime_profile, identity)
receipt = {
    "scope": "official_rollout_smoke",
    "status": "running",
    "synthetic": False,
    "benchmark_report": False,
    "policy": "upstream demo_policy (zero joint targets)",
    "config": asdict(config),
    "source": identity,
    "episodes_requested": 1,
}
atomic_json(directory / "receipt.json", receipt)
env = {
    **worker_environment(source_root=source),
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "ACCEPT_EULA": "Y",
    "PRIVACY_CONSENT": "Y",
    "EVAL_NUM": "1",
    "ROBODOJO_RUN_ID": directory.name,
    "LIA_ROBODOJO_NATIVE_DIR": str(directory / "native"),
}
# Validate the active full dependency snapshot in the worker interpreter, without
# refreshing its receipt. A stale audit must fail before the official CLI starts.
precheck = """
import json, platform, sys
from pathlib import Path
from lia_robodojo.runtime import verify_installation
profile, source = sys.argv[1:]
verify_installation(profile, Path(source))
import isaacsim
print(Path(isaacsim.__file__).parent / 'apps/isaacsim.exp.base.python.kit')
"""
server = client = None
try:
    sdk_experience = (
        subprocess.check_output(
            [config.worker_python, "-c", precheck, config.runtime_profile, str(source)],
            env=env,
            text=True,
            timeout=60,
        )
        .strip()
        .splitlines()[-1]
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    policy = [
        config.worker_python,
        str(source / "XPolicyLab/setup_policy_server.py"),
        "--config_path",
        str(source / "XPolicyLab/policy/demo_policy/deploy.yml"),
        "--overrides",
        f"port={port}",
        "host=127.0.0.1",
        "bench_name=RoboDojo",
        f"task_name={config.task}",
        "ckpt_name=demo",
        "env_cfg_type=arx_x5",
        f"seed={config.benchmark_seed}",
        "policy_name=demo_policy",
        "action_type=joint",
    ]
    command = [
        config.worker_python,
        str(source / "src/eval_client/main.py"),
        "--task_name",
        config.task,
        "--num_envs",
        "1",
        "--env_cfg_type",
        "arx_x5",
        "--device_id",
        "0",
        "--policy_name",
        "demo_policy",
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "--protocol",
        "ws",
        "--additional_info",
        "ckpt_name=demo,action_type=joint",
        "--seed",
        str(config.benchmark_seed),
        "--headless",
        "--enable_cameras",
    ]
    # AppLauncher parses the existing main.py arguments before registering its
    # own flags. At that stage argparse abbreviates --device to --device_id,
    # which expects an integer. Keep main.py's device_id=0 and the launcher's
    # cuda:0 default instead of passing that ambiguous option.
    if config.runtime_profile == "isaac61":
        command += ["--experience", sdk_experience]
    receipt.update(policy_command=policy, rollout_command=command)
    atomic_json(directory / "receipt.json", receipt)
    with (
        (directory / "policy.log").open("wb") as policy_log,
        (directory / "rollout.log").open("wb") as rollout_log,
    ):
        server = subprocess.Popen(
            policy,
            cwd=source,
            env=env,
            stdout=policy_log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + 30
        while True:
            if server.poll() is not None:
                raise RuntimeError(
                    f"official demo server exited {server.returncode}; see policy.log"
                )
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("official demo server startup timed out")
                time.sleep(0.1)
        client = subprocess.Popen(
            command,
            cwd=source,
            env=env,
            stdout=rollout_log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        code = client.wait(timeout=900)
        receipt["worker_exit_code"] = code
        if code:
            raise RuntimeError(f"official rollout exited {code}; see rollout.log")
    result = json.loads((directory / "native/_result.json").read_text())
    if result["eval_time"] != 1:
        raise ValueError(
            "official rollout did not complete the requested episode count"
        )
    ids = [result["details"][str(i)]["layout_id"] for i in range(result["eval_time"])]
    episodes = normalize_native(result, ids)
    expected_videos = set()
    for episode in episodes:
        tag = "success" if episode["success"] else "fail"
        episode["videos"] = {}
        for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            video = (
                directory
                / "native"
                / f"episode_{episode['episode']:07d}_{camera}_{tag}.mp4"
            )
            data = inspect_video(video)
            if (data["width"], data["height"]) != (640, 480) or int(
                data["nb_read_frames"]
            ) < 2:
                raise ValueError("official camera output is incomplete")
            episode["videos"][camera] = data
            expected_videos.add(video.name)
    if expected_videos != {
        p.name for p in (directory / "native").glob("episode_*.mp4")
    }:
        raise ValueError(
            "official video episode identities disagree with native results"
        )
    receipt.update(status="passed", episodes=episodes)
except BaseException as error:
    receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
    raise
finally:
    for process in (client, server):
        if process is not None:
            stop_process_group(process)
    receipt["policy_process_exit_code"] = server.returncode if server else None
    atomic_json(directory / "receipt.json", receipt)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "scope": receipt["scope"],
                "output": str(directory),
            }
        ),
        flush=True,
    )

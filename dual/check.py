"""Contract and transport check. Does not connect to ROS or robot SDKs."""

import json
import sys
import time
from pathlib import Path
import numpy as np
from deploy.fr3_sharpa_control.plan import DeploymentSettings
from deploy.fr3_sharpa_runtime import config
from deploy.fr3_sharpa_runtime.model_loader import checkpoint_contract
from deploy.fr3_sharpa_runtime.rtc_stream import RTCTimeline
from deploy.fr3_sharpa_runtime.runtime import SharpaRuntime
from .setup import IDENTITY
from .replay import PROMPTS


def probe():
    runtime = SharpaRuntime(train_rtc=True)
    metadata = runtime.inspect_metadata(require_rtc=True)
    observation = {"observation/state": np.zeros(58, np.float32), "prompt": PROMPTS[0]}
    for key, height in (("image", 400), ("left_wrist_image", 480), ("right_wrist_image", 480)):
        observation["observation/" + key] = np.zeros((height, 640, 3), np.uint8)
    actions = None
    timings = []
    for i in range(12):
        start = time.monotonic()
        context = None
        if i >= 2:
            stream = RTCTimeline(actions, start, 1.0)
            context = stream.snapshot(
                start, delay_steps=10, schedule="exp", weight=5.0, hard_prefix=True
            )
        _, actions, _ = runtime.infer_chunk(observation, rtc_context=context, response_timeout=2)
        elapsed = time.monotonic() - start
        timings.append(round(1000 * elapsed, 2))
        if i == 1 and elapsed >= 0.2:
            raise TimeoutError(f"Initial 200 ms deadline: {timings}")
        if context:
            np.testing.assert_allclose(
                actions[:10], context["previous_actions"][:10], atol=1e-5, rtol=1e-5
            )
            stream.install(actions, runtime.last_receipt, time.monotonic())
    print("Local policy", metadata["dual_policy"], "round trips ms", timings)


if __name__ == "__main__":
    settings = json.loads(Path(".deployment/control_last.json").read_text())
    plan = DeploymentSettings(**settings).plan()
    meta = checkpoint_contract()
    if meta["train_rtc"]["record_sha256"] != IDENTITY:
        raise ValueError("Wrong checkpoint identity")
    if not (
        plan["port"] == config.POLICY_PORT == 19769
        and meta["action_dim"] == 58
        and meta["action_horizon"] == 50
        and meta["action_hz"] == 30
        and meta["train_rtc"]["max_delay"] == 10
        and tuple(meta["task_prompts"][str(i)] for i in range(3)) == PROMPTS
        and meta["camera_mapping"] == dict(head="cam0", left_wrist="cam1", right_wrist="cam2")
    ):
        raise ValueError("Unexpected local config")
    print(plan["task_label"], plan["home_label"], meta["checkpoint"], meta["camera_mapping"])
    if "--probe" in sys.argv:
        probe()

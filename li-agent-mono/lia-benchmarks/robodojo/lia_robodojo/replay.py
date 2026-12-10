"""Compare a direct official action loop with Inspect across fresh native processes."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import traceback
import uuid

import numpy as np

from lia_robodojo.configuration import RunConfig
from lia_robodojo.client import stop_process_group
from lia_workbench.record.storage import atomic_json
from lia_robodojo.runtime import worker_environment


def compare_rgb(a: np.ndarray, b: np.ndarray, runtime_profile: str) -> dict:
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("native/adapter image shape or RGB dtype mismatch")
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
    result = {
        "mean_abs": float(delta.mean()),
        "max_abs": int(delta.max()),
        "p99_abs": float(np.quantile(delta, 0.99)),
    }
    if runtime_profile == "isaac61":
        # Same-runtime native repeats have MAE 0.67–1.27 and p99 up to 12
        # (RTX temporal sampling). Wire pixels are checked exactly by SHA256.
        failed = result["mean_abs"] > 2 or result["p99_abs"] > 16
    else:
        failed = result["mean_abs"] > 0.05 or result["max_abs"] > 2
    if failed:
        raise ValueError(f"native/adapter RGB differs: {result}")
    return result


def _sample(directory: Path, index: int, observation: dict, outcome=None):
    cameras = {}
    for camera, image in observation["images"].items():
        path = directory / f"obs{index:04d}-{camera}.npy"
        np.save(path, image, allow_pickle=False)
        cameras[camera] = path.name
    return {
        "state": {k: np.asarray(v).tolist() for k, v in observation["state"].items()},
        "state_time": observation["state_time"],
        "image_times": observation["image_times"],
        "instruction": observation["instruction"],
        "images": cameras,
        "outcome": outcome,
    }


def _native_baseline(config_path: Path, directory: Path, steps: int):
    # No Inspect import on the baseline side. Targets are sent directly to take_action.
    from lia_robodojo.native import NativeBackend

    config = RunConfig(**json.loads(config_path.read_text()))
    directory.mkdir(parents=True, exist_ok=True)
    backend = NativeBackend(config, directory / "native")
    try:
        reset = backend.reset(config.layout_ids[0], None)
        observation = reset["observation"]
        target = observation["state"]["joint_target_state"].copy()
        actions, samples = [], [_sample(directory, 0, observation)]
        for index in range(steps):
            current = target.copy()
            if index:
                # Distinct coordinated arm targets and distinct grippers expose swapped slots.
                current[2] += 0.01
                current[9] -= 0.01
                current[6], current[13] = 0.6, 0.4
            actions.append(current.tolist())
            action = {
                "left_arm_joint_state": current[0:6],
                "left_ee_joint_state": current[6:7],
                "right_arm_joint_state": current[7:13],
                "right_ee_joint_state": current[13:14],
            }
            # Read the official environment directly. Do not use bridge step,
            # native_action, native_observation or native_outcome on this side.
            env = backend.env
            before = int(env.sim._sim_step_counter)
            env.take_action(action)
            done = bool(env.end_flag[0])
            if 0 in env.unstable_envs:
                raise RuntimeError("native baseline layout was excluded")
            raw = env.last_native_observation[0] if done else env.get_obs()
            fields = (
                "left_arm_joint_state",
                "left_ee_joint_state",
                "right_arm_joint_state",
                "right_ee_joint_state",
                "left_ee_pose",
                "right_ee_pose",
            )
            state = {k: np.asarray(raw["state"][k], dtype=np.float64) for k in fields}
            state["joint_target_state"] = np.concatenate([state[k] for k in fields[:4]])
            timestamp = int(env.sim._sim_step_counter) * float(env.sim.physics_dt)
            images = {
                k: np.asarray(raw["vision"][k]["color"])
                for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")
            }
            direct = {
                "images": images,
                "state": state,
                "state_time": timestamp,
                "image_times": {k: timestamp for k in images},
                "instruction": raw["instruction"],
            }
            won = bool(done and env.success[0])
            truncated = bool(
                done and not won and env.take_action_cnt[0] >= env.step_lim
            )
            outcome = {
                "complete": done,
                "success": won,
                "terminated": bool(done and not truncated),
                "truncated": truncated,
                "termination_reason": "success"
                if won
                else "native_step_limit"
                if truncated
                else "task_failure"
                if done
                else None,
                "reward": float(env.last_native_reward[0]),
                "score": 1.0
                if won
                else float(env.reward_manager.get_score()[0]) / 100
                if hasattr(env, "get_score")
                else 0.0,
                "policy_actions": int(env.take_action_cnt[0]),
                "physics_step": int(env.sim._sim_step_counter),
                "physics_steps": int(env.sim._sim_step_counter) - before,
                "sim_dt": float(env.sim.physics_dt),
            }
            samples.append(_sample(directory, index + 1, direct, outcome))
            if done:
                env.finalize_eval([0])
                break
        atomic_json(
            directory / "trace.json",
            {
                "actions": actions,
                "samples": samples,
                "reset": reset["metadata"],
                "source": backend.describe()["identity"],
            },
        )
        if not samples[-1]["outcome"]["complete"]:
            backend.abort("trace_validation_cutoff")
    finally:
        failed = sys.exc_info()[0] is not None
        if failed:
            traceback.print_exc()
        backend.close(exit_code=int(failed))


def compare_trace(config: RunConfig, *, steps=6) -> Path:
    from inspect_robots import Observation
    from inspect_robots.controller import DefaultController
    from inspect_robots.rollout import rollout
    from inspect_robots.logging import NullSink
    from lia_robodojo.embodiment import NativeBoundsApprover, RoboDojoEmbodiment
    from lia_robodojo.policies import TracePolicy
    from lia_robodojo.task import make_task

    if config.synthetic:
        raise ValueError(
            "native-vs-adapter traces require the official simulator runtime"
        )
    if steps < 2:
        raise ValueError("a trace needs at least two distinct coordinated targets")
    config = replace(
        config.resolved(),
        run_id=config.run_id or "trace-" + uuid.uuid4().hex[:12],
        layout_ids=(config.layout_ids[0],),
    )
    directory = Path(config.output_root) / config.run_id
    directory.mkdir(parents=True, exist_ok=False)
    baseline = directory / "baseline"
    baseline.mkdir()
    config_path = directory / "config.json"
    atomic_json(config_path, asdict(config))
    env = worker_environment()
    with (directory / "baseline.log").open("wb") as log:
        process = subprocess.Popen(
            [
                config.worker_python,
                "-m",
                __name__,
                "--baseline",
                str(config_path),
                str(baseline),
                str(steps),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            process.wait(
                timeout=config.startup_timeout_s + steps * config.timeout_s + 60
            )
        finally:
            stop_process_group(process)
    if process.returncode or not (baseline / "trace.json").is_file():
        raise RuntimeError(
            f"native baseline failed with exit {process.returncode}; see {directory / 'baseline.log'}"
        )
    native = json.loads((baseline / "trace.json").read_text())
    body = RoboDojoEmbodiment(config, run_dir=directory / "adapter")
    support = any(r.get("type") == "support" for r in body.description["robots"])
    scene = next(iter(make_task(config).scenes))
    adapter = directory / "adapter"
    try:
        record = rollout(
            TracePolicy(body.info, native["actions"]),
            body,
            scene,
            seed=None,
            epoch=0,
            sink=NullSink(),
            max_steps=len(native["actions"]),
            controller=DefaultController(),
            approver=NativeBoundsApprover(body.info.action_space),
        )
        samples = [_sample(adapter, 0, asdict(record.steps[0].observation))]
        for step in record.steps:
            samples.append(
                _sample(
                    adapter,
                    step.t + 1,
                    asdict(step.result.observation),
                    step.result.info["robodojo"],
                )
            )
        atomic_json(
            adapter / "trace.json",
            {
                "actions": [s.action.data.tolist() for s in record.steps],
                "samples": samples,
            },
        )
    finally:
        receipt = body.finish()
    if receipt["exit_code"] != 0:
        raise RuntimeError("adapter worker did not exit cleanly")
    if len(samples) != len(native["samples"]):
        raise ValueError("native and Inspect traces have different action counts")
    np.testing.assert_array_equal(
        native["actions"], [s.action.data for s in record.steps]
    )
    checks = []
    for index, (a, b) in enumerate(zip(native["samples"], samples)):
        if (
            a["instruction"] != b["instruction"]
            or a["state_time"] != b["state_time"]
            or a["image_times"] != b["image_times"]
        ):
            raise ValueError(
                f"native/adapter sample identity or timing differs at sample {index}"
            )
        state_delta = max(
            float(np.max(np.abs(np.asarray(a["state"][k]) - np.asarray(b["state"][k]))))
            for k in a["state"]
        )
        if state_delta > 1e-5:
            raise ValueError(
                f"native/adapter state differs by {state_delta} at sample {index}"
            )
        image_deltas = {}
        for camera in a["images"]:
            ia, ib = (
                np.load(baseline / a["images"][camera]),
                np.load(adapter / b["images"][camera]),
            )
            image_deltas[camera] = compare_rgb(ia, ib, config.runtime_profile)
        if index:
            for key in (
                "reward",
                "success",
                "score",
                "complete",
                "terminated",
                "truncated",
                "termination_reason",
                "policy_actions",
                "physics_step",
                "physics_steps",
                "sim_dt",
            ):
                if a["outcome"][key] != b["outcome"][key]:
                    raise ValueError(f"native/adapter {key} differs at action {index}")
            minimum = round(1 / (body.info.control_hz * a["outcome"]["sim_dt"]))
            if a["outcome"]["physics_steps"] < minimum or (
                not support and a["outcome"]["physics_steps"] != minimum
            ):
                raise ValueError(
                    "native policy/physics timing disagrees with the configured action interval"
                )
        checks.append(
            {"sample": index, "max_state_error": state_delta, "images": image_deltas}
        )
    atomic_json(
        directory / "comparison.json",
        {
            "status": "passed",
            "scope": "native_adapter_trace",
            "run_id": config.run_id,
            "task": config.task,
            "layout_id": config.layout_ids[0],
            "benchmark_seed": config.benchmark_seed,
            "source": native["source"],
            "actions": len(record.steps),
            "state_atol": 1e-5,
            "rgb_mean_atol": 2 if config.runtime_profile == "isaac61" else 0.05,
            "rgb_p99_atol": 16 if config.runtime_profile == "isaac61" else None,
            "rgb_max_atol": None if config.runtime_profile == "isaac61" else 2,
            "wire_rgb_integrity": "sha256 checked on every reset/action observation",
            "samples": checks,
            "adapter_worker_exit_code": receipt["exit_code"],
        },
    )
    return directory


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--baseline":
        raise SystemExit("use lia-robodojo trace")
    _native_baseline(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))

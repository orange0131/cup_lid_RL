"""Standalone left GELLO with an optional Sharpa glove input."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from inspect_robots.scene import Scene
from lia_robots.robots.devices import fr3v2, sharpa

from .expo_intervention import Intervention, JointTargetExecution as _GelloExecution


@dataclass(frozen=True)
class _TeleopSettings:
    control_hz: float
    joint_names: tuple[str, ...]
    max_runtime_s: float
    track_error: float = 0.25
    track_hold_s: float = 0.5

    def __post_init__(self):
        if any(
            not math.isfinite(value) or value <= 0
            for value in (
                self.control_hz,
                self.max_runtime_s,
                self.track_error,
                self.track_hold_s,
            )
        ):
            raise ValueError(
                "teleoperation timing and tracking limits must be positive"
            )


class _NoPolicy:
    def __init__(self, settings):
        self.settings = settings

    def invalidate(self):
        pass

    def submit_observation(self, observation):
        raise RuntimeError("standalone GELLO cannot execute a policy")


def teleoperate(body, source, settings, seconds, log):
    if (
        body.info.control_hz != settings.control_hz
        or tuple(body.info.action_space.semantics.dim_labels) != settings.joint_names
    ):
        raise ValueError("standalone GELLO body differs from its joint/rate contract")
    source.reset()
    try:
        body.reset(Scene("single_franka_gello", "Manual left GELLO teleoperation"))
        print(
            f"GELLO 控制后端：{getattr(body, 'teleop_backend', 'gello_impedance')}，1 kHz 阻抗控制。",
            flush=True,
        )
        execution = _GelloExecution(
            body,
            _NoPolicy(settings),
            log,
            lambda: False,
            enforce_runtime_limit=seconds != 0,
        )
        operator = Intervention(source, execution, log)
        operator._hold("hold")
        deadline = time.monotonic()
        end = deadline + seconds if seconds else None
        while end is None or time.monotonic() < end:
            execution.poll()
            qg, stamp, events, down = source.poll()
            if ("resume", "pressed") in events:
                print("独立遥操模式：C 不启用策略；踩下 A 切换遥操／保持。", flush=True)
            sample = (
                qg,
                stamp,
                [(key, edge) for key, edge in events if key != "resume"],
                down - {"resume"},
            )
            operator.observe(sample)
            if operator.finish_requested:
                return "pedal_b"
            observation = body.get_observation()
            action, metadata = operator.tick(observation, sample)
            log(
                {
                    "event": "gello_teleop_sample",
                    "state": observation.state["joint_pos"],
                    "state_time": observation.state_time,
                    "gello_joints": qg,
                    "gello_sample_monotonic_s": stamp,
                    "reference_action": action,
                    "metadata": metadata,
                }
            )
            deadline += 1 / settings.control_hz
            remaining = deadline - time.monotonic()
            if remaining < -1 / settings.control_hz:
                raise TimeoutError(
                    "local control loop missed a full "
                    f"{1000 / settings.control_hz:g} ms period"
                )
            time.sleep(max(0, remaining))
        return "time_limit"
    finally:
        body.stop()
        log({"event": "stop", "confirmed": True})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json",
    )
    parser.add_argument(
        "--gello-settings",
        default="lia-workbench/lia_workbench/experiments/expo-ft/gello.local.json",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=60.0,
        help="runtime in seconds; 0 runs until stopped",
    )
    parser.add_argument(
        "--teleop-backend", choices=("gello_impedance", "streaming_impedance")
    )
    parser.add_argument("--recover-hand", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error("--seconds must be finite and non-negative (0 means unlimited)")
    if not sys.stdin.isatty():
        parser.error("standalone GELLO requires an interactive terminal")
    options = json.loads(Path(args.config).read_text())
    is_sharpa = options.get("robot_profile") == "left_fr3_sharpa_position_v2"
    teleop_backend = args.teleop_backend or options.get("teleop_backend")
    if is_sharpa and teleop_backend not in (None, "streaming_impedance"):
        parser.error("Sharpa teleoperation requires streaming_impedance")
    if args.recover_hand and not is_sharpa:
        parser.error("--recover-hand requires the Sharpa profile")
    policy_options = options.get("policy", {})
    settings = _TeleopSettings(
        control_hz=30 if is_sharpa else 20,
        joint_names=fr3v2("left").joints + (sharpa("left").joints if is_sharpa else ()),
        max_runtime_s=args.seconds + 2 if args.seconds else 120.0,
        **{
            name: policy_options[name]
            for name in ("track_error", "track_hold_s")
            if name in policy_options
        },
    )
    if policy_options.get("speed_scale", 1) != 1:
        parser.error("standalone GELLO requires speed_scale=1")
    answer = input(
        "独立 GELLO：松开全部踏板，按 Enter 准备；q + Enter 退出。\n"
        "准备后踩下 A 开始遥操，再踩 A 保持；松开 A 不切换，B 停止退出，C 无策略可恢复。"
    ).strip()
    if answer:
        return

    from lia_robots.robots.franka_single import franka_single
    from lia_robots.teleop.gello import GelloInput
    from lia_workbench import init

    factory, input_type = franka_single, GelloInput
    body_options = dict(control_mode="gello_impedance")
    if is_sharpa:
        from lia_robots.robots.franka_single_sharpa import franka_single_sharpa
        from lia_robots.teleop.gello_sharpa import GelloSharpaInput

        factory, input_type = franka_single_sharpa, GelloSharpaInput
        body_options = dict(recover_hand=args.recover_hand)
    run = init(project="expo-ft", name="single-left-gello", config=vars(args))
    try:
        with ExitStack() as resources:
            source = input_type(json.loads(Path(args.gello_settings).read_text()))
            resources.callback(source.close)
            body = factory(
                options["robot_config"],
                with_cameras=False,
                **body_options,
                **({"teleop_backend": teleop_backend} if teleop_backend else {}),
            )
            resources.callback(body.close)
            run.log({"event": "operator_input", **source.identity})
            reason = teleoperate(body, source, settings, args.seconds, run.log)
            run.log({"event": "gello_teleop_finished", "reason": reason})
    except BaseException:
        run.finish(exit_code=1)
        raise
    else:
        run.finish()
        print("独立遥操已停止并退出；未评分、未写入 EXPO replay。", flush=True)


if __name__ == "__main__":
    main()

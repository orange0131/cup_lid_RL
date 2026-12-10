"""Compose the checkpoint-bound left Franka/Sharpa deployment."""

import argparse
import json
import os
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("check", "probe", "dry-run", "run", "home", "prepare-hand")
    )
    parser.add_argument(
        "--config",
        default="lia-workbench/lia_workbench/experiments/expo-ft/config.sharpa15000.json",
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--recover-hand", action="store_true")
    parser.add_argument("--home-file")
    parser.add_argument("--home-duration", type=float)
    parser.add_argument("--home-tolerance", type=float)
    parser.add_argument("--home-timeout", type=float)
    args = parser.parse_args(argv)
    if args.recover_hand and args.mode != "run":
        parser.error("--recover-hand requires run mode")
    if args.mode in ("home", "prepare-hand") and args.steps is not None:
        parser.error("--steps is only valid for probe, dry-run or run")
    if args.mode != "home" and any(
        getattr(args, key) is not None
        for key in ("home_file", "home_duration", "home_tolerance", "home_timeout")
    ):
        parser.error("--home-* options require home mode")
    os.chdir(Path(__file__).resolve().parents[4])
    from lia_policies.pi05_single_franka.sharpa import SharpaConfig
    from lia_robots.robots.franka_single_sharpa import (
        config,
        franka_single_sharpa,
        franka_single_sharpa_arm,
    )

    options = json.loads(Path(args.config).read_text())
    if args.recover_hand:
        options["recover_hand"] = True
    cfg = config(options["robot_config"], arm_backend=options["arm_backend"])
    body = (
        franka_single_sharpa_arm(
            options["robot_config"], arm_backend=options["arm_backend"]
        )
        if args.mode == "home"
        else franka_single_sharpa(
            options["robot_config"],
            arm_backend=options["arm_backend"],
            recover_hand=options.get("recover_hand", False),
        )
    )
    try:
        if args.mode in ("home", "check"):
            from lia_policies.pi05_single_franka.home import HomeConfig

            options["home_file"] = str(
                Path(
                    args.home_file
                    or options.get("home_file")
                    or Path(__file__).with_name("recorded_left_sharpa_home.json")
                ).resolve()
            )
            options.update(
                {
                    key: value
                    for key, value in dict(
                        home_duration_s=args.home_duration,
                        home_tolerance_rad=args.home_tolerance,
                        home_timeout_s=args.home_timeout,
                    ).items()
                    if value is not None
                }
            )
            home = HomeConfig.from_file(
                options["home_file"],
                hold_other_joints=args.mode != "home",
                **{
                    name: options["home_" + name]
                    for name in ("duration_s", "tolerance_rad", "timeout_s")
                    if "home_" + name in options
                },
            )
            home.validate_action_space(body.info.action_space)
        policy = None if args.mode == "home" else SharpaConfig(**options["policy"])
        if policy is not None and (
            tuple(body.info.action_space.semantics.dim_labels) != policy.joint_names
            or cfg.control_hz != policy.control_hz
        ):
            raise ValueError("Sharpa policy and robot joint/time contracts differ")
    finally:
        body.close()
    if args.mode == "check":
        print(
            json.dumps(
                dict(
                    status="assets_checked",
                    hardware_connected=False,
                    action_dim=29,
                    control_hz=cfg.control_hz,
                    arm_backend=cfg.arm_backend,
                    device_id=cfg.device_id,
                    hand_device_id=cfg.hand_device_id,
                    home_target_rad=home.target,
                    home_duration_s=home.duration_s,
                ),
                indent=2,
            )
        )
        return
    options["mode"] = args.mode.replace("-", "_")
    if args.steps is not None:
        options["max_steps"] = args.steps
    command = [
        sys.executable,
        "-m",
        "lia_workbench.cli",
        "run",
        "lia-workbench/lia_workbench/experiments/expo-ft/experiment.py",
        "--project",
        "expo-ft",
        "--name",
        "cap-sharpa-" + args.mode,
    ]
    for key, value in options.items():
        command.extend(["--param", key + "=" + json.dumps(value, ensure_ascii=False)])
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()

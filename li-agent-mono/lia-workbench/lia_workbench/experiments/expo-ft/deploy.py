"""Run the single-left-arm deployment through the root Pixi environment."""

import argparse
import json
import os
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "probe", "dry-run", "run", "home"))
    parser.add_argument(
        "--config",
        default="lia-workbench/lia_workbench/experiments/expo-ft/config.single-left.json",
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--speed-scale", type=float)
    parser.add_argument("--execute-steps", type=int)
    parser.add_argument("--arm-backend", choices=("trajectory", "streaming_impedance"))
    parser.add_argument("--execution-mode", choices=("step", "timed_trajectory"))
    parser.add_argument(
        "--home-file",
        help="recorded left-arm home JSON; defaults to the bundled target",
    )
    parser.add_argument(
        "--home-duration",
        type=float,
        help="cosine motion duration in seconds (default: 8)",
    )
    parser.add_argument(
        "--home-tolerance",
        type=float,
        help="maximum measured joint residual in radians (default: 0.02)",
    )
    parser.add_argument(
        "--home-timeout",
        type=float,
        help="extra execution and feedback timeout in seconds (default: 30)",
    )
    args = parser.parse_args(argv)
    if args.mode != "home" and any(
        getattr(args, key) is not None
        for key in ("home_file", "home_duration", "home_tolerance", "home_timeout")
    ):
        parser.error("--home-* options require home mode")
    if args.mode == "home" and any(
        getattr(args, key) is not None
        for key in ("steps", "speed_scale", "execute_steps", "execution_mode")
    ):
        parser.error(
            "home uses --home-duration/--home-tolerance/--home-timeout instead of inference options"
        )
    root = Path(__file__).resolve().parents[4]
    os.chdir(root)
    from lia_policies.pi05_single_franka import SingleFrankaConfig
    from lia_policies.pi05_single_franka.preflight import check_assets
    from lia_robots.robots.franka_single import config as body_config, franka_single

    config = json.loads(Path(args.config).read_text())
    if args.arm_backend is not None:
        config["arm_backend"] = args.arm_backend
    backend_options = (
        {"arm_backend": config["arm_backend"]} if "arm_backend" in config else {}
    )
    if args.execution_mode is not None:
        config["execution_mode"] = args.execution_mode
    for name in ("speed_scale", "execute_steps"):
        if getattr(args, name) is not None:
            config["policy"][name] = getattr(args, name)
    if args.mode == "home":
        from lia_policies.pi05_single_franka.home import HomeConfig

        home_file = (
            args.home_file
            or config.get("home_file")
            or str(Path(__file__).with_name("recorded_left_home.json"))
        )
        config["home_file"] = str(Path(home_file).resolve())
        overrides = {
            "home_duration_s": args.home_duration,
            "home_tolerance_rad": args.home_tolerance,
            "home_timeout_s": args.home_timeout,
        }
        config.update(
            {key: value for key, value in overrides.items() if value is not None}
        )
        home = HomeConfig.from_file(
            config["home_file"],
            **{
                name: config["home_" + name]
                for name in ("duration_s", "tolerance_rad", "timeout_s")
                if "home_" + name in config
            },
        )
        body = franka_single(
            config["robot_config"], with_cameras=False, **backend_options
        )
        try:
            home.body_target(body.info.action_space)
        finally:
            body.close()
    else:
        policy = SingleFrankaConfig(**config["policy"])
        cfg = body_config(config["robot_config"], **backend_options)
        body = franka_single(config["robot_config"], **backend_options)
        body.close()
        if cfg.control_hz != policy.control_hz:
            raise ValueError("body and Policy rates must match")
        report = check_assets(
            policy,
            config.get(
                "dataset_root",
                "/home/litchi/ZH/remote-2/datasets-pi05/cap_lerobot_v2.1",
            ),
        )
    if args.mode == "check":
        print(
            json.dumps(
                {
                    "status": "assets_checked",
                    **report,
                    "robot_id": cfg.robot_id,
                    "device_id": cfg.device_id,
                    "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
                    "hardware_connected": False,
                    "execution_mode": config.get("execution_mode", "step"),
                    "arm_backend": cfg.arm_backend,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    config["mode"] = args.mode.replace("-", "_")
    if args.steps is not None:
        config["max_steps"] = args.steps
    command = [
        sys.executable,
        "-m",
        "lia_workbench.cli",
        "run",
        "lia-workbench/lia_workbench/experiments/expo-ft/experiment.py",
        "--project",
        "expo-ft",
        "--name",
        "cap-v21-" + args.mode,
    ]
    for key, value in config.items():
        command.extend(["--param", key + "=" + json.dumps(value, ensure_ascii=False)])
    os.execv(sys.executable, command)


if __name__ == "__main__":
    raise SystemExit(main())

"""Compose a robot-independent scene with optional simulated device integrations."""

import argparse
from dataclasses import asdict
import json
from importlib.metadata import version
import os
from pathlib import Path
import re
import signal
import time
import traceback

from .config import load_sim_config
from .scenes import available_scenes, load_scene_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, action="append", default=[])
    parser.add_argument("--scene", help="Built-in scene name or external scene YAML")
    parser.add_argument("--list-scenes", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument(
        "overrides", nargs="*", help="Structured runtime overrides, e.g. physics_hz=120"
    )
    args = parser.parse_args(argv)
    if args.list_scenes:
        print("\n".join(available_scenes()))
        return 0
    overrides = list(args.overrides)
    for key, value in (
        ("scene", args.scene),
        ("headless", True if args.headless else None),
        ("cameras", False if args.no_cameras else None),
        ("output", args.output),
        ("seed", args.seed),
        ("duration_s", args.duration),
    ):
        if value is not None:
            overrides.append(
                f"{key}={str(value).lower() if isinstance(value, bool) else value}"
            )
    runtime = load_sim_config(config_file=args.config, overrides=overrides)
    runtime.robot_configs.extend(str(path) for path in args.robot_config)
    scene = load_scene_config(runtime.scene)
    output = Path(runtime.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("ready.json", "shutdown.json"):
        (output / name).unlink(missing_ok=True)
    from .robots import create_robot_backend

    backends = [
        create_robot_backend(path, runtime, output) for path in runtime.robot_configs
    ]
    identities = [backend.robot_id for backend in backends]
    if len(set(identities)) != len(identities) or any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", identity) for identity in identities
    ):
        parser.error("Robot instances must have distinct USD-compatible identities")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": runtime.headless})
    node = timeline = events = executor = None
    code, clean = 0, False
    try:
        from .isaac.world import World

        world = World(scene, output)
        world.prepare()
        for backend in backends:
            backend.prepare()
        stage = world.populate(runtime.seed)
        for backend in backends:
            backend.populate(stage)
        print(f"SCENE BUILT: {scene.name}, robots={identities}", flush=True)
        (output / "runtime.json").write_text(
            json.dumps(
                {
                    "simulator": asdict(runtime),
                    "isaacsim_version": version("isaacsim"),
                    "robots": [backend.describe() for backend in backends],
                    "scene": asdict(scene),
                    "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
                    "clock_source": "isaac_physics",
                    "backend": "PhysX",
                },
                indent=2,
            )
        )
        if not args.build_only:
            import carb
            import isaacsim.core.experimental.utils.app as app_utils
            import omni.timeline
            from isaacsim.core.simulation_manager import SimulationManager

            extensions = ["isaacsim.ros2.bridge", "isaacsim.ros2.sim_control"]
            if backends:
                extensions.append("isaacsim.ros2.control")
            for extension in extensions:
                app_utils.enable_extension(extension)
            app.update()
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.parameter import Parameter
            from rcl_interfaces.msg import SetParametersResult
            from .isaac.sensors import world_cameras, graph

            sensors = world_cameras(stage, scene, runtime) if runtime.cameras else {}
            if runtime.cameras:
                for backend in backends:
                    streams = backend.cameras(stage)
                    if set(sensors) & set(streams):
                        raise ValueError(
                            "World and robot cameras must have distinct names"
                        )
                    sensors.update(streams)
            controls = [backend.control_spec() for backend in backends]
            namespaces = [control["namespace"] for control in controls]
            if len(set(namespaces)) != len(namespaces):
                raise ValueError("Robot controller namespaces must be distinct")
            graph(stage, sensors, controls)
            SimulationManager.setup_simulation(
                dt=1 / runtime.physics_hz, device=runtime.physics_device
            )
            stage.GetRootLayer().Export(str(output / "scene.usda"))
            if not rclpy.ok():
                rclpy.init(args=[])
            node = rclpy.create_node(
                "lia_sim", parameter_overrides=[Parameter("use_sim_time", value=True)]
            )
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            for backend in backends:
                backend.start(node, stage)
            node.declare_parameter("seed", runtime.seed)

            def set_seed(parameters):
                seeds = [
                    parameter for parameter in parameters if parameter.name == "seed"
                ]
                if not seeds:
                    return SetParametersResult(successful=True)
                if (
                    len(parameters) != 1
                    or seeds[0].type_ != Parameter.Type.INTEGER
                    or not 0 <= seeds[0].value < 2**32
                ):
                    return SetParametersResult(
                        successful=False,
                        reason="Set seed separately as an integer in [0, 2**32)",
                    )
                runtime.seed = seeds[0].value
                return SetParametersResult(successful=True)

            node.add_on_set_parameters_callback(set_seed)
            timeline = omni.timeline.get_timeline_interface()

            def on_stop(event):
                if event.type == int(omni.timeline.TimelineEventType.STOP):
                    world.reset(runtime.seed)
                    for backend in backends:
                        backend.reset()
                    (output / "ready.json").unlink(missing_ok=True)

            events = timeline.get_timeline_event_stream().create_subscription_to_pop(
                on_stop
            )
            running = True

            def stop(*_):
                nonlocal running
                running = False

            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            carb.settings.get_settings().set(
                "/app/runLoops/main/rateLimitEnabled", True
            )
            carb.settings.get_settings().set(
                "/app/runLoops/main/rateLimitFrequency", runtime.physics_hz
            )
            timeline.play()
            start = time.monotonic()
            while (
                running
                and app.is_running()
                and (
                    not runtime.duration_s
                    or time.monotonic() - start < runtime.duration_s
                )
            ):
                app.update()
                for _ in range(8):
                    executor.spin_once(timeout_sec=0)
                if timeline.is_playing():
                    ready = [backend.poll() for backend in backends]
                    if all(ready) and not (output / "ready.json").exists():
                        (output / "ready.json").write_text(
                            json.dumps(
                                {
                                    "pid": os.getpid(),
                                    "scene": scene.name,
                                    "robot_ids": identities,
                                    "time_ns": node.get_clock().now().nanoseconds,
                                    "physics_device": str(
                                        SimulationManager.get_device()
                                    ),
                                    "gpu_dynamics": SimulationManager.is_gpu_dynamics_enabled(),
                                }
                            )
                        )
            clean = True
        else:
            stage.GetRootLayer().Export(str(output / "scene.usda"))
            clean = True
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        cleanup = []
        if timeline is not None:

            def stop_timeline():
                timeline.stop()
                for _ in range(3):
                    app.update()

            cleanup.append(stop_timeline)
        cleanup.extend(backend.close for backend in backends)
        if executor is not None:
            cleanup.append(executor.shutdown)
        if node is not None:
            cleanup.append(node.destroy_node)
        for close in cleanup:
            try:
                close()
            except Exception:
                traceback.print_exc()
                code, clean = 1, False
        events = None
        (output / "ready.json").unlink(missing_ok=True)
        (output / "shutdown.json").write_text(
            json.dumps({"clean": clean, "exit_code": code, "pid": os.getpid()})
        )
        # Isaac's fast shutdown exits the process, so persist evidence first and
        # pass the actual error status through to the native application.
        app.close(exit_code=code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

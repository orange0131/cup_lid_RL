"""Launch the external Isaac planner while Isaac retains execution ownership."""

import json
import math
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml

from lia_moveit_isaac.configuration import load_configuration


def _exit(event, context, *, initializer=False):
    if context.is_shutdown or (initializer and event.returncode == 0):
        return []
    # Shutdown alone makes ros2 launch return zero; a failure must reach supervisors.
    raise RuntimeError(f"Isaac planning node exited unexpectedly: {event.returncode}")


def generate_nodes(context):
    timeout = float(LaunchConfiguration("scene_timeout").perform(context))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("scene_timeout must be finite and positive")
    params, metadata = load_configuration()
    output = LaunchConfiguration("output").perform(context)
    if output:
        path = Path(output).resolve()
        path.mkdir(parents=True, exist_ok=True)
        files = {
            "robot.urdf": params["robot_description"],
            "robot.srdf": params["robot_description_semantic"],
            "move_group.yaml": yaml.safe_dump({"/**": {"ros__parameters": params}}),
        }
        for name, content in files.items():
            (path / name).write_text(content)
        (path / "configuration.json").write_text(json.dumps(metadata, indent=2) + "\n")
    nodes = [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="screen",
            parameters=[
                {"use_sim_time": True, "robot_description": params["robot_description"]}
            ],
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            name="move_group",
            output="screen",
            parameters=[params],
        ),
    ]
    for transform in metadata["static_transforms"]:
        args = [
            "--frame-id",
            transform["parent"],
            "--child-frame-id",
            transform["child"],
        ]
        for flag, value in zip(
            ("x", "y", "z", "qx", "qy", "qz", "qw"),
            transform["xyz"] + transform["xyzw"],
            strict=True,
        ):
            args += ["--" + flag, str(float(value))]
        nodes.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="static_" + transform["child"],
                arguments=args,
                output="screen",
                parameters=[{"use_sim_time": True}],
            )
        )
    initializer = Node(
        package="lia_moveit_isaac",
        executable="initialize-scene",
        arguments=["--timeout", str(timeout)],
        output="screen",
    )
    handlers = [
        RegisterEventHandler(OnProcessExit(target_action=node, on_exit=_exit))
        for node in nodes
    ]
    handlers.append(
        RegisterEventHandler(
            OnProcessExit(
                target_action=initializer,
                on_exit=lambda event, ctx: _exit(event, ctx, initializer=True),
            )
        )
    )
    return handlers + nodes + [initializer]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "output",
                default_value="",
                description="Optional deployment evidence directory",
            ),
            DeclareLaunchArgument(
                "scene_timeout",
                default_value="30",
                description="Wall-time deadline for table initialization",
            ),
            OpaqueFunction(function=generate_nodes),
        ]
    )

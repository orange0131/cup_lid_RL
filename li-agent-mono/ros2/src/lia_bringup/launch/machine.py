"""Scoped driver composition and exit supervision for one station launch."""

from launch.actions import (
    EmitEvent,
    GroupAction,
    IncludeLaunchDescription,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def include(package, filename, **arguments):
    return GroupAction(
        scoped=True,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [FindPackageShare(package), "launch", filename]
                    )
                ),
                launch_arguments={
                    key: str(value).lower() if isinstance(value, bool) else str(value)
                    for key, value in arguments.items()
                }.items(),
            )
        ],
    )


def supervise(*, completion_nodes=()):
    """Own this launch invocation; declared initializer nodes may finish successfully."""
    completion_nodes = frozenset(completion_nodes)
    stopping = False

    def on_exit(event, context):
        nonlocal stopping
        if stopping or context.is_shutdown:
            return []
        node = event.action
        if (
            event.returncode == 0
            and isinstance(node, Node)
            and node.node_package is not None
        ):
            identity = tuple(
                perform_substitutions(
                    context, normalize_to_list_of_substitutions(value)
                )
                for value in (node.node_package, node.node_executable)
            )
            if identity in completion_nodes:
                return []
        stopping = True
        return [
            EmitEvent(
                event=Shutdown(
                    reason=f"hardware process exited: {event.process_name} ({event.returncode})"
                )
            )
        ]

    return RegisterEventHandler(OnProcessExit(on_exit=on_exit))

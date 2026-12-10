from pathlib import Path
import runpy

from launch import LaunchContext
from launch.actions import ExecuteProcess
from launch.events import Shutdown
from launch.events.process import ProcessExited
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import pytest


MACHINE = Path(__file__).parents[1] / "launch/machine.py"


@pytest.mark.parametrize(
    "package,executable,command,returncode,shutting_down,expected",
    [
        ("controller_manager", "spawner", ["/ros/spawner"], 0, False, False),
        ("controller_manager", "spawner", ["python", "/ros/spawner"], 0, False, False),
        ("controller_manager", "spawner", ["/ros/spawner"], 1, False, True),
        ("controller_manager", "ros2_control_node", ["manager"], 0, False, True),
        ("wuji_hand_driver", "wuji-hand-2-driver", ["hand"], -15, False, True),
        ("rclcpp_components", "component_container", ["camera"], 1, False, True),
        ("another_driver", "spawner", ["/ros/spawner"], 0, False, True),
        ("driver", "worker", ["worker", "spawner"], 0, False, True),
        (None, None, ["worker", "spawner"], 0, False, True),
        ("driver", "worker", ["worker"], 1, True, False),
    ],
)
def test_declared_initializers_and_required_processes(
    package, executable, command, returncode, shutting_down, expected
):
    context = LaunchContext()
    context._set_is_shutdown(shutting_down)
    registration = runpy.run_path(str(MACHINE))["supervise"](
        completion_nodes=(("controller_manager", "spawner"),)
    )
    registration.execute(context)
    action = (
        Node(package=package, executable=executable)
        if package
        else ExecuteProcess(cmd=command)
    )
    event = ProcessExited(
        action=action,
        name="device",
        cmd=command,
        cwd=None,
        env=None,
        pid=123,
        returncode=returncode,
    )
    assert context.would_handle_event(event)
    result = registration.event_handler.handle(event, context)
    if expected:
        assert len(result) == 1 and isinstance(result[0].event, Shutdown)
        assert (
            result[0].event.reason == f"hardware process exited: device ({returncode})"
        )
        assert registration.event_handler.handle(event, context) == []
    else:
        assert result == []


def test_initializer_identity_supports_ros_substitutions():
    context = LaunchContext()
    context.launch_configurations.update(
        package="controller_manager", executable="spawner"
    )
    registration = runpy.run_path(str(MACHINE))["supervise"](
        completion_nodes=(("controller_manager", "spawner"),)
    )
    action = Node(
        package=LaunchConfiguration("package"),
        executable=LaunchConfiguration("executable"),
    )
    event = ProcessExited(
        action=action,
        name="init",
        cmd=["python", "init"],
        cwd=None,
        env=None,
        pid=123,
        returncode=0,
    )
    assert registration.event_handler.handle(event, context) == []


@pytest.mark.parametrize("returncode", [0, 7])
def test_required_process_exit_cleans_up_other_owned_processes(
    tmp_path, monkeypatch, returncode
):
    import asyncio
    import sys

    from launch import LaunchDescription, LaunchService
    from launch.actions import RegisterEventHandler
    from launch.event_handlers import OnProcessExit, OnShutdown

    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "logs"))
    ready = tmp_path / "ready"
    worker = ExecuteProcess(
        cmd=[
            sys.executable,
            "-c",
            "from pathlib import Path; import sys,time; Path(sys.argv[1]).touch(); time.sleep(30)",
            str(ready),
        ],
        output="log",
    )
    exiting = ExecuteProcess(
        cmd=[
            sys.executable,
            "-c",
            "from pathlib import Path; import sys,time\nwhile not Path(sys.argv[1]).exists(): time.sleep(0.01)\nsys.exit(int(sys.argv[2]))",
            str(ready),
            str(returncode),
        ],
        output="log",
    )
    exits, shutdowns = [], []
    service = LaunchService()
    service.include_launch_description(
        LaunchDescription(
            [
                runpy.run_path(str(MACHINE))["supervise"](),
                RegisterEventHandler(
                    OnProcessExit(
                        on_exit=lambda event, context: exits.append(event.action)
                    )
                ),
                RegisterEventHandler(
                    OnShutdown(
                        on_shutdown=lambda event, context: shutdowns.append(
                            event.reason
                        )
                    )
                ),
                worker,
                exiting,
            ]
        )
    )

    async def run():
        task = asyncio.create_task(service.run_async())
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=10)
        finally:
            if not task.done():
                await service.shutdown()
                await asyncio.wait_for(task, timeout=10)

    asyncio.run(run())
    assert ready.exists()
    assert set(exits) == {worker, exiting}
    assert len(shutdowns) == 1
    assert shutdowns[0].startswith("hardware process exited:")

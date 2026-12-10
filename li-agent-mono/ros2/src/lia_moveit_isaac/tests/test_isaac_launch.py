"""Exercise the node graph and distinguish initializer success from faults."""

import runpy
from pathlib import Path
from types import SimpleNamespace

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
import pytest


def expanded(overrides=None):
    namespace = runpy.run_path(
        str(
            Path(get_package_share_directory("lia_moveit_isaac"))
            / "launch/moveit.launch.py"
        )
    )
    context = LaunchContext()
    for entity in namespace["generate_launch_description"]().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
    context.launch_configurations.update(overrides or {})
    return namespace, context, namespace["generate_nodes"](context)


def test_plan_only_node_graph_and_clock(tmp_path):
    _, context, actions = expanded({"output": str(tmp_path)})
    nodes = [action for action in actions if isinstance(action, Node)]
    assert [node.node_package for node in nodes] == [
        "robot_state_publisher",
        "moveit_ros_move_group",
        "tf2_ros",
        "tf2_ros",
        "tf2_ros",
        "lia_moveit_isaac",
    ]
    assert len(actions) == 12
    params = {
        k: v
        for p in evaluate_parameters(context, nodes[1]._Node__parameters)
        if isinstance(p, dict)
        for k, v in p.items()
    }
    assert params["use_sim_time"] is True
    assert params["allow_trajectory_execution"] is False
    assert params["moveit_manage_controllers"] is False
    assert "moveit_controller_manager" not in params
    assert tuple(params["planning_pipelines"]) == (
        "ompl",
        "pilz_industrial_motion_planner",
    )
    assert (
        params["disable_capabilities"] == "move_group/MoveGroupExecuteTrajectoryAction"
    )
    assert all(
        "cam0_color_optical_frame" not in str(node._Node__arguments)
        for node in nodes[2:5]
    )
    assert (tmp_path / "robot.urdf").exists()
    assert (tmp_path / "configuration.json").exists()


def test_required_node_exit_and_initializer_success():
    namespace, context, _ = expanded()
    for code in (0, 1, -9):
        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            namespace["_exit"](SimpleNamespace(returncode=code), context)
    assert (
        namespace["_exit"](SimpleNamespace(returncode=0), context, initializer=True)
        == []
    )
    with pytest.raises(RuntimeError):
        namespace["_exit"](SimpleNamespace(returncode=1), context, initializer=True)
    context._set_is_shutdown(True)
    assert namespace["_exit"](SimpleNamespace(returncode=-2), context) == []


@pytest.mark.parametrize("timeout", ["0", "-1", "nan", "inf"])
def test_invalid_scene_deadline(timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        expanded({"scene_timeout": timeout})

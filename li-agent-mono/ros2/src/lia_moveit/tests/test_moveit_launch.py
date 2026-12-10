import os
import runpy
from pathlib import Path

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.utilities import perform_substitutions
from launch_ros.actions import Node
import pytest


os.environ.setdefault("ROS_LOG_DIR", "/tmp/lia_test_ros_logs")
LAUNCH_FILE = Path(__file__).resolve().parents[1] / "launch" / "moveit.launch.py"


def _namespace():
    return runpy.run_path(str(LAUNCH_FILE))


def test_state_only_bringup_schedules_no_command_controller_spawner():
    actions = _namespace()["_sequenced_controller_spawners"](
        namespace="left",
        state_controllers=[
            "joint_state_broadcaster",
            "left_franka_robot_state_broadcaster",
        ],
        command_controllers=["left_arm_controller"],
        activate_command_controllers=False,
    )

    assert len(actions) == 1
    assert isinstance(actions[0], Node)
    assert actions[0]._Node__arguments[:3] == [
        "joint_state_broadcaster",
        "left_franka_robot_state_broadcaster",
        "--activate-as-group",
    ]


def test_command_controller_is_scheduled_after_state_spawner():
    actions = _namespace()["_sequenced_controller_spawners"](
        namespace="left",
        state_controllers=[
            "joint_state_broadcaster",
            "left_franka_robot_state_broadcaster",
        ],
        command_controllers=["left_arm_controller"],
        activate_command_controllers=True,
    )

    assert len(actions) == 2
    assert isinstance(actions[0], Node)
    assert isinstance(actions[1], RegisterEventHandler)


def test_default_robot_ips_follow_left_then_right_order():
    description = _namespace()["generate_launch_description"]()
    arguments = {
        entity.name: entity
        for entity in description.entities
        if isinstance(entity, DeclareLaunchArgument)
    }

    assert (
        perform_substitutions(
            LaunchContext(),
            arguments["robot_ips"].default_value,
        )
        == "['172.16.26.3','172.16.26.2']"
    )


def _expanded(overrides=None):
    namespace = _namespace()
    context = LaunchContext()
    for entity in namespace["generate_launch_description"]().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
    context.launch_configurations.update(overrides or {})
    return namespace["generate_robot_nodes"](context), context


def test_external_backend_never_starts_a_local_controller_manager():
    from launch.utilities import perform_substitutions

    nodes, context = _expanded({"external_joint_states": "true", "use_rviz": "false"})
    packages = [node.node_package for node in nodes if isinstance(node, Node)]
    assert "controller_manager" not in packages
    assert "joint_state_publisher" not in packages
    assert "moveit_ros_move_group" in packages


def test_tf_rate_is_explicit_and_preserves_the_real_default():
    from launch_ros.utilities import evaluate_parameters
    import pytest

    for overrides, expected in [({}, 20.0), ({"tf_publish_rate": "100.0"}, 100.0)]:
        nodes, context = _expanded(
            {"external_joint_states": "true", "use_rviz": "false", **overrides}
        )
        rsp = next(
            node
            for node in nodes
            if isinstance(node, Node) and node.node_package == "robot_state_publisher"
        )
        parameters = evaluate_parameters(context, rsp._Node__parameters)
        assert any(
            value.get("publish_frequency") == expected
            for value in parameters
            if isinstance(value, dict)
        )
    for invalid in ("0", "-1", "nan", "inf"):
        with pytest.raises(ValueError, match="tf_publish_rate"):
            _expanded({"tf_publish_rate": invalid})


def test_real_arm_managers_receive_their_own_control_description():
    import xml.etree.ElementTree as ET
    from launch_ros.utilities import evaluate_parameters

    nodes, context = _expanded({"use_fake_hardware": "false", "use_rviz": "false"})
    managers = [
        node
        for node in nodes
        if isinstance(node, Node)
        and node.node_package == "controller_manager"
        and node.node_executable == "ros2_control_node"
    ]
    assert len(managers) == 2
    for side, manager in zip(("left", "right"), managers):
        parameters = evaluate_parameters(context, manager._Node__parameters)
        xml = next(
            p["robot_description"]
            for p in parameters
            if isinstance(p, dict) and "robot_description" in p
        )
        system = ET.fromstring(xml).find("ros2_control")
        assert (
            system.findtext("hardware/plugin")
            == "franka_hardware/FrankaHardwareInterface"
        )
        assert [joint.get("name") for joint in system.findall("joint")] == [
            f"{side}_fr3v2_joint{i}" for i in range(1, 8)
        ]


def test_supervised_managers_use_callable_exit_handlers():
    nodes, _ = _expanded(
        {
            "use_fake_hardware": "false",
            "use_rviz": "false",
            "supervised": "true",
        }
    )
    managers = [
        node
        for node in nodes
        if isinstance(node, Node) and node.node_executable == "ros2_control_node"
    ]
    assert len(managers) == 2
    assert all(callable(node._ExecuteLocal__on_exit) for node in managers)


@pytest.mark.parametrize("side", ["left", "right"])
def test_single_arm_bringup_only_creates_selected_hardware_and_state_sources(side):
    import xml.etree.ElementTree as ET
    from launch_ros.utilities import evaluate_parameters

    nodes, context = _expanded(
        {
            "use_fake_hardware": "false",
            "use_rviz": "false",
            "start_move_group": "false",
            "active_arms": side,
        }
    )
    managers = [
        n
        for n in nodes
        if isinstance(n, Node) and n.node_executable == "ros2_control_node"
    ]
    assert len(managers) == 1
    manager = managers[0]
    manager._perform_substitutions(context)
    assert manager.expanded_node_namespace == f"/{side}"
    parameters = evaluate_parameters(context, manager._Node__parameters)
    xml = next(
        p["robot_description"]
        for p in parameters
        if isinstance(p, dict) and "robot_description" in p
    )
    system = ET.fromstring(xml).find("ros2_control")
    assert [j.get("name") for j in system.findall("joint")] == [
        f"{side}_fr3v2_joint{i}" for i in range(1, 8)
    ]
    spawners = [
        n for n in nodes if isinstance(n, Node) and n.node_executable == "spawner"
    ]
    assert len(spawners) == 1
    assert spawners[0]._Node__arguments[:2] == [
        "joint_state_broadcaster",
        f"{side}_franka_robot_state_broadcaster",
    ]
    publisher = next(
        n
        for n in nodes
        if isinstance(n, Node) and n.node_package == "joint_state_publisher"
    )
    assert list(
        evaluate_parameters(context, publisher._Node__parameters)[0]["source_list"]
    ) == [f"/{side}/franka/joint_states"]
    assert not any(
        isinstance(n, Node) and n.node_package == "moveit_ros_move_group" for n in nodes
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_fake_hardware": "true"},
        {"external_joint_states": "true"},
        {"separate_controller_managers": "false"},
        {"start_move_group": "true"},
    ],
)
def test_single_arm_selection_rejects_backends_that_require_both_arms(overrides):
    with pytest.raises(ValueError, match="Selecting one active arm"):
        _expanded(
            {
                "active_arms": "left",
                "use_fake_hardware": "false",
                "start_move_group": "false",
                **overrides,
            }
        )


def test_humble_planning_pipeline_uses_string_plugin_and_adapters():
    namespace = _namespace()
    for filename in ("ompl_planning.yaml", "pilz_planning.yaml"):
        config = namespace["load_yaml"]("lia_moveit", f"config/{filename}")
        assert isinstance(config["planning_plugin"], str)
        assert isinstance(config["request_adapters"], str)
        assert "planning_plugins" not in config
        assert all(
            adapter.startswith("default_planner_request_adapters/")
            for adapter in config["request_adapters"].split()
        )


def test_unimplemented_collision_override_does_not_silently_succeed():
    import pytest

    with pytest.raises(ValueError, match="does not read"):
        _expanded({"configure_collision_behavior": "true"})


def test_moveit_selects_matching_hand_model_and_rejects_missing_real_state_source():
    import pytest
    from launch_ros.utilities import evaluate_parameters

    for model, root_link in (
        ("lia_dual_fr3_sharpa", "left_hand_C_MC"),
        ("lia_dual_fr3_wuji", "l_wrist"),
    ):
        nodes, context = _expanded({"robot_model": model, "use_rviz": "false"})
        move_group = next(
            node
            for node in nodes
            if isinstance(node, Node) and node.node_package == "moveit_ros_move_group"
        )
        parameters = evaluate_parameters(context, move_group._Node__parameters)
        description = next(
            p["robot_description"] for p in parameters if "robot_description" in p
        )
        semantic = next(
            p["robot_description_semantic"]
            for p in parameters
            if "robot_description_semantic" in p
        )
        assert f'name="{root_link}"' in description
        assert f'name="{model}"' in semantic and 'name="left_hand"' in semantic
        with pytest.raises(ValueError, match="external_joint_states"):
            _expanded({"robot_model": model, "use_fake_hardware": "false"})
        with pytest.raises(ValueError, match="Franka gripper"):
            _expanded({"robot_model": model, "load_gripper": "true"})

import os
import ast

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

import xacro
import yaml


def load_yaml(package_name, file_path):
    package_path = get_package_share_directory(package_name)
    absolute_file_path = os.path.join(package_path, file_path)

    with open(absolute_file_path, "r") as file:
        return yaml.safe_load(file)


def _load_config_yaml(config_file):
    if os.path.isabs(config_file):
        absolute_file_path = config_file
    else:
        absolute_file_path = os.path.join(
            get_package_share_directory("lia_moveit"),
            "config",
            config_file,
        )
    with open(absolute_file_path, "r") as file:
        return yaml.safe_load(file)


def generate_robot_nodes(context):
    robot_model = LaunchConfiguration("robot_model").perform(context)
    robot_types = LaunchConfiguration("robot_types").perform(context)
    robot_ips = LaunchConfiguration("robot_ips").perform(context)
    arm_prefixes = LaunchConfiguration("arm_prefixes").perform(context)
    namespace = LaunchConfiguration("namespace").perform(context)
    load_gripper = LaunchConfiguration("load_gripper").perform(context)
    if robot_model != "lia_dual_fr3" and load_gripper.lower() in ("true", "1"):
        raise ValueError(
            "load_gripper selects the Franka gripper and cannot be combined with a dexterous-hand model"
        )
    move_group_log_level = LaunchConfiguration("move_group_log_level").perform(context)
    moveit_controllers_file = LaunchConfiguration("moveit_controllers_file").perform(
        context
    )
    joint_limits_file = LaunchConfiguration("joint_limits_file").perform(context)

    lia_urdf_xacro_file = PathJoinSubstitution(
        [
            FindPackageShare("lia_robot_description"),
            "robots",
            robot_model,
            f"{robot_model}.urdf.xacro",
        ]
    ).perform(context)

    robot_description = {
        "robot_description": xacro.process_file(
            lia_urdf_xacro_file,
            mappings={
                "ros2_control": "false",
                "robot_types": robot_types,
                "robot_ips": robot_ips,
                "arm_prefixes": arm_prefixes,
                "hand": load_gripper,
            },
        ).toprettyxml(indent="  ")
    }

    lia_semantic_xacro_file = PathJoinSubstitution(
        [
            FindPackageShare("lia_robot_description"),
            "robots",
            robot_model,
            f"{robot_model}.srdf.xacro",
        ]
    ).perform(context)

    robot_description_semantic = {
        "robot_description_semantic": xacro.process_file(
            lia_semantic_xacro_file,
            mappings={
                "robot_types": robot_types,
                "arm_prefixes": arm_prefixes,
                "hand": load_gripper,
            },
        ).toprettyxml(indent="  ")
    }

    kinematics_config = {
        "robot_description_kinematics": load_yaml(
            "lia_moveit", "config/kinematics.yaml"
        )
    }

    if ast.literal_eval(robot_types) != ["fr3v2", "fr3v2"] or ast.literal_eval(
        arm_prefixes
    ) != ["left", "right"]:
        raise ValueError(
            "Bundled MoveIt configs require two fr3v2 arms with left/right prefixes"
        )

    robot_family = "fr3v2" if "fr3v2" in robot_types else "fr3"
    if not joint_limits_file:
        joint_limits_file = f"lia_{robot_family}_joint_limits.yaml"
    robot_description_planning = _load_config_yaml(joint_limits_file)
    robot_description_planning.update(
        load_yaml("lia_moveit", "config/pilz_cartesian_limits.yaml")
    )
    joint_limits_config = {"robot_description_planning": robot_description_planning}

    ompl_planning_pipeline_config = {
        "ompl": load_yaml("lia_moveit", "config/ompl_planning.yaml")
    }
    pilz_planning_pipeline_config = {
        "pilz_industrial_motion_planner": load_yaml(
            "lia_moveit", "config/pilz_planning.yaml"
        )
    }
    planning_pipelines_config = {
        "planning_pipelines": ["ompl", "pilz_industrial_motion_planner"],
        "default_planning_pipeline": "ompl",
    }

    if not moveit_controllers_file:
        moveit_controllers_file = f"lia_{robot_family}_controllers.yaml"
    moveit_controllers = {
        "moveit_simple_controller_manager": _load_config_yaml(moveit_controllers_file),
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
    }

    trajectory_execution = {
        "moveit_manage_controllers": True,
        "trajectory_execution.allowed_execution_duration_scaling": 1.2,
        "trajectory_execution.allowed_goal_duration_margin": 0.5,
        "trajectory_execution.allowed_start_tolerance": 0.01,
    }

    planning_scene_monitor_parameters = {
        "publish_planning_scene": True,
        "publish_geometry_updates": True,
        "publish_state_updates": True,
        "publish_transforms_updates": True,
    }

    run_move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        namespace=namespace,
        arguments=["--ros-args", "--log-level", move_group_log_level],
        parameters=[
            robot_description,
            robot_description_semantic,
            kinematics_config,
            joint_limits_config,
            planning_pipelines_config,
            ompl_planning_pipeline_config,
            pilz_planning_pipeline_config,
            trajectory_execution,
            moveit_controllers,
            planning_scene_monitor_parameters,
        ],
    )

    return [run_move_group_node]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot_model",
                default_value="lia_dual_fr3",
                choices=["lia_dual_fr3", "lia_dual_fr3_sharpa", "lia_dual_fr3_wuji"],
                description="Assembled robot URDF/SRDF variant.",
            ),
            DeclareLaunchArgument(
                "robot_types",
                default_value="['fr3v2','fr3v2']",
                description="Types of the robot arms as a string list.",
            ),
            DeclareLaunchArgument(
                "robot_ips",
                default_value="['172.16.26.3','172.16.26.2']",
                description="IP addresses of the robot arms as a string list.",
            ),
            DeclareLaunchArgument(
                "arm_prefixes",
                default_value="['left','right']",
                description="Arm prefixes as a string list.",
            ),
            DeclareLaunchArgument(
                "namespace",
                default_value="",
                description="Namespace for the robot.",
            ),
            DeclareLaunchArgument(
                "load_gripper",
                default_value="false",
                description="Whether to load grippers.",
            ),
            DeclareLaunchArgument(
                "moveit_controllers_file",
                default_value="",
                description=(
                    "MoveIt simple-controller YAML from the config directory, or an absolute path. "
                    "Empty auto-selects fr3/fr3v2 from robot_types."
                ),
            ),
            DeclareLaunchArgument(
                "joint_limits_file",
                default_value="",
                description=(
                    "MoveIt joint-limit YAML from the config directory, or an absolute path. "
                    "Empty auto-selects fr3/fr3v2 from robot_types."
                ),
            ),
            DeclareLaunchArgument(
                "move_group_log_level",
                default_value="info",
                description=(
                    "ROS log level passed to move_group. Use "
                    "moveit_ros.planning_scene_monitor.planning_scene_monitor:=error "
                    "to suppress disconnected camera-frame planning-scene warnings."
                ),
            ),
            OpaqueFunction(function=generate_robot_nodes),
        ]
    )

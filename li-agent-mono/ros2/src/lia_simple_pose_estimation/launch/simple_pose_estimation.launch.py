from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _launch_node(context):
    overrides = {}
    for name in ("use_sim_time", "depth_image_topic", "camera_info_topic"):
        value = LaunchConfiguration(name)
        if value.perform(context):
            overrides[name] = ParameterValue(
                value, value_type=bool if name == "use_sim_time" else str
            )
    return [
        Node(
            package="lia_simple_pose_estimation",
            executable="simple-pose-estimator",
            name="lia_simple_pose_estimator",
            output="screen",
            emulate_tty=True,
            parameters=[LaunchConfiguration("params_file"), overrides],
        )
    ]


def generate_launch_description():
    default_params_file = PathJoinSubstitution(
        [
            FindPackageShare("lia_simple_pose_estimation"),
            "config",
            "simple_pose_estimation.yaml",
        ]
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params_file,
                description="Simple pose estimator ROS parameter file.",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="",
                description="Use the ROS simulation clock; empty keeps the parameter file value.",
            ),
            DeclareLaunchArgument(
                "depth_image_topic",
                default_value="",
                description="Registered depth topic; empty keeps the parameter file value.",
            ),
            DeclareLaunchArgument(
                "camera_info_topic",
                default_value="",
                description="CameraInfo topic; empty keeps the parameter file value.",
            ),
            OpaqueFunction(function=_launch_node),
        ]
    )

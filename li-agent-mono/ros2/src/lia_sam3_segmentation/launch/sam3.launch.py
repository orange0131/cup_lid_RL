from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _launch_node(context):
    overrides = {}
    for name in ("use_sim_time", "color_image_topic", "model_checkpoint_path"):
        value = LaunchConfiguration(name)
        if value.perform(context):
            overrides[name] = ParameterValue(
                value, value_type=bool if name == "use_sim_time" else str
            )
    return [
        Node(
            package="lia_sam3_segmentation",
            executable="sam3-segment-by-text",
            name="sam3_segment_by_text",
            output="screen",
            emulate_tty=True,
            parameters=[LaunchConfiguration("params_file"), overrides],
        )
    ]


def generate_launch_description():
    default_params_file = PathJoinSubstitution(
        [
            FindPackageShare("lia_sam3_segmentation"),
            "config",
            "sam3.yaml",
        ]
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params_file,
                description="SAM3 node ROS parameter file.",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="",
                description="Use the ROS simulation clock; empty keeps the parameter file value.",
            ),
            DeclareLaunchArgument(
                "color_image_topic",
                default_value="",
                description="Color image topic; empty keeps the parameter file value.",
            ),
            DeclareLaunchArgument(
                "model_checkpoint_path",
                default_value="",
                description="SAM3 checkpoint; empty keeps the parameter file / LIA_SAM3_CHECKPOINT.",
            ),
            OpaqueFunction(function=_launch_node),
        ]
    )

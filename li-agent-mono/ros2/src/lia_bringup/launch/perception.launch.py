"""Start SAM3, simple pose estimation and calibrated scene geometry."""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    actions = [
        DeclareLaunchArgument(
            "calibration_dir",
            description="Absolute calibration directory for the selected installation.",
        )
    ]
    for name, package, launch_file, config_file in (
        ("sam3", "lia_sam3_segmentation", "sam3.launch.py", "sam3.yaml"),
        (
            "pose",
            "lia_simple_pose_estimation",
            "simple_pose_estimation.launch.py",
            "simple_pose_estimation.yaml",
        ),
        (
            "calibration",
            "lia_scene_calibration",
            "calibrated_tf.launch.py",
            "calibration.yaml",
        ),
    ):
        params_argument = f"{name}_params_file"
        defaults = (
            {}
            if name == "calibration"
            else {
                "default_value": PathJoinSubstitution(
                    [FindPackageShare(package), "config", config_file]
                ),
            }
        )
        actions.append(
            DeclareLaunchArgument(
                params_argument,
                **defaults,
                description=f"ROS parameter file for {name}.",
            )
        )
        launch_arguments = {"params_file": LaunchConfiguration(params_argument)}
        if name == "calibration":
            launch_arguments["calibration_dir"] = LaunchConfiguration("calibration_dir")
        actions.append(
            GroupAction(
                scoped=True,
                actions=[
                    # Calibration only does small matrix operations; a full BLAS team
                    # competes with both camera pipelines and real-time arm feedback.
                    *(
                        [
                            SetEnvironmentVariable(variable, "1")
                            for variable in (
                                "OMP_NUM_THREADS",
                                "MKL_NUM_THREADS",
                                "OPENBLAS_NUM_THREADS",
                            )
                        ]
                        if name == "calibration"
                        else []
                    ),
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(
                            PathJoinSubstitution(
                                [
                                    FindPackageShare(package),
                                    "launch",
                                    launch_file,
                                ]
                            )
                        ),
                        launch_arguments=launch_arguments.items(),
                    ),
                ],
            )
        )
    return LaunchDescription(actions)

"""Physical FR3 mix station: two FR3v2 arms, Sharpa/G20 hands and two 435Le cameras."""

from pathlib import Path
import runpy

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

machine = runpy.run_path(str(Path(__file__).with_name("machine.py")))
include, supervise = machine["include"], machine["supervise"]


def compose(context):
    from lia_robots.robots.franka_lsharpa_rg20 import config

    body = config(LaunchConfiguration("robot_config").perform(context))
    if body.use_sim_time:
        raise ValueError("fr3_mix launches physical devices; use a real robot config")
    devices = body.device_ids
    return [
        supervise(completion_nodes=(("controller_manager", "spawner"),)),
        include(
            "lia_moveit",
            "moveit.launch.py",
            robot_model="lia_dual_fr3",
            robot_ips=repr([devices["left_arm"], devices["right_arm"]]),
            use_fake_hardware=False,
            separate_controller_managers=True,
            start_arm_controllers=True,
            external_joint_states=False,
            start_move_group=False,
            supervised=True,
            use_rviz=False,
        ),
        include(
            "lia_bringup",
            "hands.launch.py",
            sharpa_serial=devices["left_hand"],
            g20_can=devices["right_hand"],
        ),
        include(
            "lia_bringup",
            "dual_435le.launch.py",
            camera_count=2,
            cam0_serial_number=devices["cam0"],
            cam1_serial_number=devices["cam1"],
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot_config",
                default_value="data/robots/franka_lsharpa_rg20.real.yaml",
            ),
            OpaqueFunction(function=compose),
        ]
    )

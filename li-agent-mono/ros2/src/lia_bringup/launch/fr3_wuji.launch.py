"""Physical FR3 Wuji station: two FR3v2 arms, two Wuji hands, a head 435Le and wrist 305s."""

from pathlib import Path
import runpy

import yaml

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.substitutions import LaunchConfiguration

machine = runpy.run_path(str(Path(__file__).with_name("machine.py")))
include, supervise = machine["include"], machine["supervise"]


def compose(context):
    from lia_robots.robots.franka_wuji import config

    body = config(LaunchConfiguration("robot_config").perform(context))
    if body.use_sim_time:
        raise ValueError("fr3_wuji launches physical devices; use a real robot config")
    devices = body.device_ids

    actions = [
        SetEnvironmentVariable(name, "1")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    ]
    actions.extend(
        [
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
                "wuji_hand_driver",
                "wuji_hand_2.launch.py",
                enable_left=True,
                enable_right=True,
                left_serial=devices["left_hand"],
                right_serial=devices["right_hand"],
            ),
        ]
    )
    for name, driver, profile_file, delay in (
        ("cam0", "gemini435_le.launch.py", "wuji_head_camera.yaml", 0.0),
        ("cam1", "gemini305.launch.py", "wuji_wrist_camera.yaml", 6.0),
        ("cam2", "gemini305.launch.py", "wuji_wrist_camera.yaml", 9.0),
    ):
        camera = body.cameras[name]
        profile = yaml.safe_load(
            (Path(__file__).parents[1] / "config" / profile_file).read_text()
        )
        if name == "cam0":
            profile.update(
                depth_width=camera.width,
                depth_height=camera.height,
                preset_resolution_config=f"{camera.width}, {camera.height}, 1, 1",
            )
        camera_launch = include(
            "orbbec_camera",
            driver,
            camera_name=name,
            serial_number=devices[name],
            device_num=3,
            color_width=camera.width,
            color_height=camera.height,
            **profile,
        )
        actions.append(TimerAction(period=delay, actions=[camera_launch]))
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot_config", default_value="data/robots/franka_wuji.real.yaml"
            ),
            OpaqueFunction(function=compose),
        ]
    )

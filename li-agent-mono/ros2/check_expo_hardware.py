"""Check the EXPO ROS installation without initializing nodes or opening devices."""

import importlib
import json
import os
from pathlib import Path
import sys
import subprocess
import xml.etree.ElementTree as ET

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from rclpy.utilities import get_rmw_implementation_identifier


def main():
    root = Path(os.environ["PIXI_PROJECT_ROOT"]).resolve()
    prefix = Path(sys.prefix).resolve()
    overlay = (root / "ros2/install/expo-ft").resolve()
    result = {
        "python": sys.executable,
        "ros_distro": os.environ.get("ROS_DISTRO"),
        "domain": os.environ.get("ROS_DOMAIN_ID", "0"),
        "rmw": get_rmw_implementation_identifier(),
        "packages": {},
        "libraries": {},
        "errors": [],
    }
    if os.environ.get("ROS_DISTRO") != "humble":
        result["errors"].append("ROS_DISTRO must be humble")
    packages = (
        "controller_manager",
        "joint_trajectory_controller",
        "joint_state_broadcaster",
        "franka_description",
        "franka_msgs",
        "franka_hardware",
        "franka_semantic_components",
        "franka_robot_state_broadcaster",
        "lia_franka_controllers",
        "lia_robot_description",
        "lia_moveit",
        "moveit_ros_move_group",
        "orbbec_camera",
        "orbbec_camera_msgs",
        "linker_hand_o30i_ros2_sdk",
        "lia_bringup",
        "image_proc",
        "cv_bridge",
    )
    for name in packages:
        try:
            package_prefix = Path(get_package_prefix(name)).resolve()
            if not (
                package_prefix.is_relative_to(prefix)
                or package_prefix.is_relative_to(overlay)
            ):
                raise RuntimeError(f"foreign ROS prefix: {package_prefix}")
            share = Path(get_package_share_directory(name))
            result["packages"][name] = {
                "prefix": str(package_prefix),
                "version": ET.parse(share / "package.xml").findtext("version"),
            }
        except Exception as error:
            result["errors"].append(f"{name}: {error}")
    for name in (
        "rclpy",
        "cv_bridge",
        "cv2",
        "numpy",
        "can",
        "usb.core",
        "tabulate",
        "wcwidth",
        "franka_msgs.msg",
        "orbbec_camera_msgs.msg",
        "linker_hand_o30i_ros2_sdk.linker_hand_o30i",
    ):
        try:
            importlib.import_module(name)
        except Exception as error:
            result["errors"].append(f"import {name}: {error}")
    libraries = {
        "libusb": os.environ.get("LINKER_HAND_LIBUSB_PATH")
        or str(prefix / "lib/libusb-1.0.so"),
        "libcanbus": os.environ.get("LINKER_HAND_CANBUS_PATH")
        or "/usr/local/lib/libcanbus.so",
    }
    for package, filename in (
        ("franka_hardware", "libfranka_hardware.so"),
        ("franka_robot_state_broadcaster", "libfranka_robot_state_broadcaster.so"),
        ("lia_franka_controllers", "liblia_franka_controllers.so"),
        ("orbbec_camera", "liborbbec_camera.so"),
    ):
        if package in result["packages"]:
            libraries[package] = str(
                Path(result["packages"][package]["prefix"]) / "lib" / filename
            )
    for name, filename in libraries.items():
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import ctypes,sys; [ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL) for p in sys.argv[1:]]",
                    *([libraries["libusb"]] if name == "libcanbus" else []),
                    filename,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            result["libraries"][name] = filename
        except subprocess.CalledProcessError as error:
            result["errors"].append(f"load {name}: {error.stderr.strip()}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return bool(result["errors"])


if __name__ == "__main__":
    sys.exit(main())

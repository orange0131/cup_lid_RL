# Selected ROS vendor sources

This directory is a tree-shaken, source-build input for the selected FR3
deployment. It is not a mirror of the upstream repositories.

- `franka_ros2/` contains exactly the four retained ROS packages, the shared
  Apache license/notice, and the two formatting configurations referenced by
  retained package tests.
- `franka_description/` is the complete initial 2.8.0 package. Its resource
  graph is intentionally not mesh-pruned in this migration wave.
- `libfranka/` is provided by the RoboStack conda package (`==0.20.4`, the
  Humble channel build); only its upstream Apache license/notice were ever
  kept here and they now live upstream.

The retained `franka_ros2` packages are version 2.5.0 from its Humble source
line; unrelated upstream packages remain deliberately absent.

- `wuji_hand_driver/` is the complete Wuji Hand 2 ROS bridge (ament_python,
  only `rclpy`/`sensor_msgs` dependencies) from the internal `litchi_hardware`
  workspace; provenance and content hashes are in its `SOURCE.json`. The
  official `wuji-sdk` Python API it wraps comes from the Pixi lockfile, not
  from this tree.

- `orbbec_camera/launch/gemini305.launch.py` is restored verbatim from
  [OrbbecSDK_ROS2 v2.8.6](https://github.com/orbbec/OrbbecSDK_ROS2/blob/44e6398d996b930dbbb7824a9778935e04ca37b0/orbbec_camera/launch/gemini305.launch.py),
  commit `44e6398d996b930dbbb7824a9778935e04ca37b0`. The retained driver identifies
  itself as 2.8.7 and already contains Gemini 305 PID handling; this restores the
  model-specific launch defaults without replacing the driver or bundled SDK.

- `linker_hand_o30_ros2_sdk/` is the O30 ROS 2 package copied from the
  `tidy_framework` vendor tree at commit `043603ff4e8f33364997b34532177d95aeac8870`.
  Its package metadata does not specify a license. The default CAN FD backend
  requires the vendor's `libcanbus.so` and `libusb-1.0.so` under `/usr/local/lib`;
  its SocketCAN backend requires `python-can`. Building the package does not
  install these runtime requirements or validate hardware communication.

- `linker_hand_o30i_ros2_sdk/` is the 3.0.1 driver used by the existing
  ROS2-Humble station, snapshotted from `/home/litchi/Humble_ws/src/vendor/`.
  It retains the O30i protocol, tactile feedback and read-only startup defaults.
  `SOURCE.json` records the source and file hashes. It is separate from the O30
  driver. Pixi supplies python-can, pyusb, tabulate, wcwidth and libusb; the
  hardware-specific CANFD library is resolved through `LINKER_HAND_CANBUS_PATH`
  or the existing `/usr/local/lib/libcanbus.so`. Building never opens a device.

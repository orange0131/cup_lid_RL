# Source

Originally copied from `litchi_hardware`, commit
`7641ffc352658c9069c529ce02a3d0f20b78891a`, directory
`ros2/src/sharpa_hand/sharpa_driver`.
Source checkout: `/home/user/workspace/litchi_hardware`.

This directory contains the ROS package, including its upstream tests. The
private `litchi-hardware[sharpa]==0.1.9` platform wheel is the local runtime
dependency, resolved by the root Pixi manifest and lockfile.

Build here with `pixi run hand-drivers-build`. The local mixed-hand launch is
`ros2 launch lia_bringup hands.launch.py sharpa_serial:=<left-hand-serial>`;
the teleoperation launch mentioned in the upstream README belongs to the
source repository.

Local changes add `recovery.py` and watchdog recovery in `node.py`. The recovery
adapter subclasses the pinned HAL 0.1.9 transports, seeds the measured position
before enabling, and reuses the SDK transport's enable/readback verification.
Only a fresh command after a watchdog stop can resume the hand. Installed HAL
and vendor SDK files are not modified.

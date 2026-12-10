# sharpa_driver

ROS 2 command, state, and tactile bridge for one or two Sharpa Wave hands.
Device discovery, SDK loading, firmware initialization, lifecycle cleanup,
and tactile channel selection remain in `litchi_hardware.hardware.sharpa`.
This package translates standard ROS messages and adds watchdog recovery
through a local adapter over the pinned HAL transports.

## Install and build

The local recovery adapter requires HAL 0.1.9. The root Pixi manifest pins this
version and resolves the private platform wheel for the active interpreter ABI:

```bash
pixi install --locked -e expo-ft
pixi run --locked -e expo-ft colcon --log-base ros2/log/expo-ft build \
  --base-paths ros2/src/vendor/sharpa_driver --packages-select sharpa_driver \
  --build-base ros2/build/expo-ft --install-base ros2/install/expo-ft --symlink-install
```

The wheel contains proprietary vendor assets and must come from the team's
private index. It must match the active CPython ABI (for example, use the
`cp312` wheel with CPython 3.12). The ROS package does not import the vendor SDK
or repeat its initialization sequence. `recovery.py` reuses its verified
enable/readback implementation when resuming after a watchdog stop.

## Run without hardware

Exercise the same HAL and ROS interfaces without device discovery:

```bash
ros2 run sharpa_driver sharpa_driver --ros-args \
  -p use_fake_hardware:=true \
  -p hand_side:=left
```

The full dual-hand launch surface is provided by
`manus_sharpa_teleop/teleop.launch.py`; its `use_fake_hardware`,
`enable_left`, `enable_right`, serial, coefficient, rate, tactile, and command
timeout arguments are forwarded to this node.

## ROS contract

The default per-hand interfaces are:

- Subscribe `/sharpa/{left,right}/command` as `sensor_msgs/JointState`.
- Publish `/sharpa/{left,right}/joint_states` as `sensor_msgs/JointState`.
- Optionally publish `/sharpa/{side}/tactile/{finger}/{raw,deformation}` as
  `sensor_msgs/Image` and `/wrench` as `geometry_msgs/WrenchStamped`.

Commands without names must contain all 22 positions in Sharpa HAL order.
Named commands may use generic joint names or names prefixed with `left_` or
`right_`; the driver reorders them before passing one `DeviceAction` to the
HAL. For real hardware, provide explicit serials when both hands are present
and verify the installation before sending motion commands:

```bash
python3 -c 'from litchi_hardware import sharpa; print(sharpa.load_sdk().__file__)'
```

With `stop_on_command_timeout_s > 0`, the watchdog disables the hand after an
accepted command stream stops. Recovery occurs only on a finite 22-joint command
whose ROS header timestamp is newer than the stop and no older than the timeout.
Before enabling, the adapter overwrites the cached device target with measured
positions, then waits for enable readback and submits the new target. Initial
connection uses the same measured-position seed before enabling. Invalid,
unstamped, old, or future commands cannot resume a stopped hand. After the first
watchdog stop, subsequent commands also retain this freshness requirement, so
delayed pre-stop packets cannot replace a new target. A resume or
command failure requests stop again and leaves the watchdog stop latched.

The fake transport preserves its current pose across the same stop/resume
sequence. There is no background re-enable or replay of a cached movement.

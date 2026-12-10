# lia_moveit

MoveIt configuration and official `move_group` launch for the dual-FR3 robot.

The package consumes the URDF/SRDF from `lia_robot_description` and bundles
OMPL/Pilz, kinematics and controller configuration. Task targets and stages belong to Policy implementations; current independent
FK/IK and empty-world planning clients live in `lia_robots.planning`. Both MoveIt launch files accept `robot_model:=lia_dual_fr3`,
`lia_dual_fr3_sharpa` or `lia_dual_fr3_wuji` and select matching URDF/SRDF files.
The default remains the bare `lia_dual_fr3`. See
[robot assembly notes](../lia_robot_description/README.md) for mounting/TCP
status and real hand-state requirements. The default model uses two `fr3v2` arms with
`left`/`right` prefixes; Franka grippers are disabled by default.

For real hardware with separate controller managers, `moveit.launch.py` accepts
`active_arms` (`both` by default, or `left` / `right`). Selecting one arm creates
only that arm's hardware manager and controller spawners, and subscribes to only
its joint-state source. This mode requires `start_move_group:=false`; the bundled
planning model still describes both arms.

## Launch

Start MoveIt with fake ros2_control hardware (enable RViz with `use_rviz:=true`):

```bash
pixi run --locked ros2 launch lia_moveit moveit.launch.py use_fake_hardware:=true use_rviz:=false
```

For planning only, with robot state supplied externally:

```bash
pixi run --locked ros2 launch lia_moveit move_group.launch.py
```

The launched MoveIt node provides the standard endpoints:

| Endpoint | Type | Use |
| --- | --- | --- |
| `/move_action` | `moveit_msgs/action/MoveGroup` | Plan with `planning_options.plan_only=true` |
| `/plan_kinematic_path` | `moveit_msgs/srv/GetMotionPlan` | Service-based planning |
| `/compute_ik` | `moveit_msgs/srv/GetPositionIK` | IK with `ik_request.robot_state` as the seed |
| `/execute_trajectory` | `moveit_msgs/action/ExecuteTrajectory` | Execute a complete MoveIt trajectory |

The Inspect Robots action stream is executed by its Embodiment. Merely having
an upstream whole-trajectory endpoint does not implement Inspect chunk execution.

## Build and verification

This package uses `ament_cmake` to install launch files, configuration and
documentation. From the repository root, use `pixi run --locked ros-build`
and `pixi run --locked ros-check`.
For a hardware-free planning/execution check after building:

```bash
pixi run --locked python ros2/src/lia_moveit/tests/smoke_fake_motion.py
```

## Client boundary

The current [Lia MoveIt client](../../../lia-robots/README.md#空环境运动规划)
requires an exact URDF digest and a static empty environment. A MoveIt deployment
with a different model, a table or other collision objects does not satisfy that
contract automatically. Official MoveIt planning and trajectory endpoints remain
separate from the Embodiment step/stop interface.

The old custom motion server and `lia.capx.motion` layer are not current APIs.
Task-specific target selection and success criteria stay in the caller; device
command and stop behavior stay in the embodiment. The checks listed above cover
this ROS package; the aggregate `ros-check` also contains unrelated calibration
compatibility tests awaiting migration.

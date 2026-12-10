# lia_moveit_isaac

External, planning-only MoveIt deployment for the persistent Isaac dual-FR3,
left Sharpa and right L20-as-G20 workcell. Isaac owns ROS 2 control and execution.

Build with `pixi run --locked ros-build`. Start Isaac first, then use
the same caller-selected ROS domain for planning:

```bash
ROS_DOMAIN_ID=230 ROS_LOCALHOST_ONLY=1 pixi run --locked \
  ros2 launch lia_moveit_isaac moveit.launch.py
```

The launch consumes `/clock` and `/joint_states`, starts `move_group`,
`robot_state_publisher`, calibrated static transforms and a bounded table initializer.
It reuses the installed `lia_moveit` IK, OMPL, Pilz and motion-limit configuration;
trajectory execution and controller management are disabled. No simulator, drivers,
fake hardware, joint-state publisher or controller manager are started.

`output:=/absolute/path` retains generated URDF/SRDF, MoveIt parameters and deployment metadata.
`scene_timeout:=30` bounds table initialization in wall seconds. Required-node
failure shuts down the launch with an error; successful initializer exit is normal.

To validate an existing deployment without modifying it:

```bash
ROS_DOMAIN_ID=230 ROS_LOCALHOST_ONLY=1 pixi run --locked \
  ros2 run lia_moveit_isaac check-ready --timeout 30
```

Readiness checks standard planning interfaces, model/semantics, simulated time,
disabled execution/controller management, complete named state and actual table
geometry. It never sends action goals or changes parameters/scene. Its stdout
contains a `READINESS_JSON=` report. State presence does not establish measured
feedback freshness or physical task success.

The installed package contains canonical config/model/mesh/table/calibration
resources from `lia-sim/src/lia_sim/`; no repository working directory or
`lia` Python imports are required. Resources are loaded from their configured paths. The complete model
retains 52 independent and five mimic joints and its existing yaw=pi base rotation.
Only fixed-body/adjacent-body hand collision exclusions are added to established
arm SRDF rules; exclusions have not been validated by sampled configurations.

The table id is `isaac_workcell_table`; deployments using the old
`lemon_workcell_table` must migrate to this launch. The calibrated `lemon_tabletop`
frame remains unchanged. No lemon, knife, attachment/contact or fracture model is
added. The right hand retains the documented uncalibrated L20-as-G20 fallback.

## Current Embodiment boundary

This deployment renames model frames and installs a table in the planning scene.
It is not the dedicated empty-world service required by the current
[`lia_robots.planning.moveit.MoveIt`](../../../lia-robots/README.md#空环境运动规划),
which checks the exact model digest and rejects world obstacles. The existence
of this ROS launch does not restore old Robot planning, trajectory execution or
the lemon-cut Workbench runner.

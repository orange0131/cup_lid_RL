# Lia Franka controllers

This ROS 2 Humble package owns three independently loadable effort
controllers. It contains no task, workflow, launch, Xacro, controller-manager
configuration, or motion-planning policy.

## Reused upstream behavior and explicit Lia extension

The Pixi ROS Humble environment pins
`joint_trajectory_controller` 2.53.1. The combined controller subclasses that
installed class instead of copying its trajectory code. The upstream base is
the sole owner of joint validation and ordering, spline interpolation,
controller-time sampling, path/goal tolerances, command timeout, action
feedback/results, preemption, cancellation, success/hold transitions, and the
standard ROS endpoints.

The exact upstream extension seam is visible in the 2.53.1 sources:

- the public virtual lifecycle and `update()` API and the protected
  `params_`, `state_current_`, `state_desired_`, `rt_is_holding_`, and ordered
  command-interface buckets are declared in
  [`joint_trajectory_controller.hpp`](https://github.com/ros-controls/ros2_controllers/blob/2.53.1/joint_trajectory_controller/include/joint_trajectory_controller/joint_trajectory_controller.hpp);
- the base update samples the desired state, applies tolerances and goal
  transitions, and writes its ordinary effort result in
  [`joint_trajectory_controller.cpp`](https://github.com/ros-controls/ros2_controllers/blob/2.53.1/joint_trajectory_controller/src/joint_trajectory_controller.cpp).

Lia's override calls that base update exactly once, reads the resulting current
and desired states, applies the explicit equations below, and overwrites the
upstream effort bucket before controller-manager writes to hardware. The
Humble bucket order is position, velocity, acceleration, effort; the named
`kUpstreamEffortInterfaceIndex` constant makes that pinned inheritance seam
auditable. Every Lia failure path overwrites all seven efforts with zero. No
upstream action callback, trajectory container, interpolation routine, or
result mapping is duplicated in this package.

ROS Humble's JTC is a `ControllerInterface`, not a chainable controller. Two
separate controllers also cannot claim the same effort interfaces. Inheritance
is therefore the smallest available Humble integration seam; a later ROS
distribution with stable JTC reference interfaces can replace it with chaining.

The implementation otherwise follows public patterns from the Franka Robotics
`franka_ros2` Humble branch (Apache-2.0):

- `franka_example_controllers/src/fr3/gravity_compensation_example_controller.cpp`:
  individual `${arm_prefix}${robot_type}_joint1..7/effort` claims, prefix
  normalization, and zero commanded additional torque on every update.
- `franka_example_controllers/src/fr3/joint_impedance_example_controller.cpp`:
  paired joint `position`/`velocity` state ordering and the visible PD law.
- `franka_example_controllers/src/fr3/joint_impedance_with_ik_example_controller.cpp`:
  `${arm_prefix}${robot_type}/{robot_model,robot_state}` semantic names,
  `FrankaRobotModel` lifecycle assignment, and Coriolis feed-forward.
- `franka_semantic_components/include/franka_semantic_components/franka_robot_model.hpp`:
  retained `getCoriolisForceVector()` and
  `getZeroJacobian(franka::Frame::kEndEffector)` APIs.
- `franka_hardware/src/franka_hardware_interface.cpp` and
  `franka_hardware/ros2_control/franka_ros2_control_macros.xacro`: retained
  model/state pointer interfaces and `${arm_prefix}${robot_type}_tcp/force.{x,y,z}`
  plus `/torque.{x,y,z}` sensor interfaces.

Upstream links are pinned to the `humble` branch:

- https://github.com/frankarobotics/franka_ros2/blob/humble/franka_example_controllers/src/fr3/gravity_compensation_example_controller.cpp
- https://github.com/frankarobotics/franka_ros2/blob/humble/franka_example_controllers/src/fr3/joint_impedance_example_controller.cpp
- https://github.com/frankarobotics/franka_ros2/blob/humble/franka_example_controllers/src/fr3/joint_impedance_with_ik_example_controller.cpp
- https://github.com/frankarobotics/franka_ros2/blob/humble/franka_semantic_components/include/franka_semantic_components/franka_robot_model.hpp
- https://github.com/frankarobotics/franka_ros2/blob/humble/franka_hardware/src/franka_hardware_interface.cpp

The official gravity example has no state claims. This package adds the TCP
wrench interfaces for diagnostics and joint position/velocity for an explicit
teaching-to-hold handoff. Wrench values never modify effort commands. The hard-coded sinusoidal goals,
unchecked positional indexing, blocking parameter discovery, collision-service
calls, MoveIt IK service, and realtime logging in the examples are deliberately
not adopted.

`arm_prefix` is the unsuffixed identity (`left`, not `left_`). A non-empty value
receives exactly one underscore, so `robot_type=fr3, arm_prefix=left` produces
`left_fr3_joint1` through `left_fr3_joint7`, `left_fr3/robot_model`,
`left_fr3/robot_state`, and `left_fr3_tcp`.

## Installed controllers and ROS endpoints

All endpoints are private to the controller node, so no extra namespace
parameter exists.

| Controller | Command input | Non-realtime output |
| --- | --- | --- |
| `GravityCompensationController` | `~/set_teaching_mode` (`lia_interfaces/SetTeachingMode`) | `~/wrench` (`WrenchStamped`), `~/teaching_state` (`lia_interfaces/TeachingState`) |
| `JointImpedanceController` | `~/command` (`JointTrajectoryPoint`) | `~/controller_state` (`JointTrajectoryControllerState`) at 50 Hz in GELLO mode |
| `JointTrajectoryCartesianAdmittanceController` | inherited `~/follow_joint_trajectory` (`FollowJointTrajectory`) and `~/joint_trajectory` (`JointTrajectory`); Lia adds `~/wrench_reference` (`WrenchStamped`) | inherited `~/state`, `~/controller_state`, and `~/query_state`; standard action feedback/result |

All three claim seven effort command interfaces. Gravity
compensation also claims six `${prefix}${robot_type}_tcp` force/torque states,
followed by seven interleaved joint position/velocity pairs.
Joint impedance claims seven interleaved position/velocity states and the two
Franka model/state interfaces. The combined controller claims all of those
states: its inherited standard `joints` list is the sole joint-name authority,
and Lia verifies the canonical `${robot}_joint1..7` pattern before deriving the
matching `${robot}/{robot_model,robot_state}` and `${robot}_tcp` resources.
There is no second `robot_type`, `arm_prefix`, or joint-list parameter in the
combined plugin.

The standalone controllers use `robot_type` and unsuffixed `arm_prefix` because
they do not inherit a standard joint-list contract. Their small naming helper
is package-private implementation code and is not installed as public API.
`wrench_frame` is the exact stamped-wrench frame contract, not another hardware
identity; no TF lookup is allowed in the controller.

## Torque and admittance equations

The optional `gello_mode=true` branch adopts the filtered measured-velocity law
from [GELLO FR3, commit 204f53a](https://github.com/wuphilipp/gello_software/blob/204f53a64bef89471a1e483b0f874f755fbd2d3a/ros2/src/franka_fr3_arm_controllers/src/joint_impedance_controller.cpp),
`calculateTauDGains_`. Attribution and Apache-2.0 terms are installed as
`NOTICE.gello` and `LICENSE.gello`. It accepts positions only:

```text
dq_filtered = (1 - k_alpha) dq_filtered + k_alpha dq_measured
tau_raw = K (q_goal - q_measured) - D dq_filtered
```

The EXPO left GELLO controller uses the upstream values `k_alpha=0.99`,
`K=[240,240,240,240,100,60,20]`, `D=[20,20,20,10,10,10,5]`, with no Coriolis
feed-forward. Existing absolute torque and torque-rate clamps still apply.
The native loop retains the latest position goal between incoming samples;
there is no FJT replacement or inferred trajectory velocity. Activation seeds
the hold from measured joints. After `command_timeout=0.2` seconds without a
valid command, it latches the measured position once and maintains damped hold;
it does not replay the old target or reduce to free-teach mode. A new valid
position goal may resume native tracking; the application separately enforces
fault latching and explicit stop. The upstream automatic initial-pose motion
and process-wide shutdown are not used.

The 50 Hz feedback carries realtime reference position, zero reference velocity,
measured position/velocity, error and bounded effort. A fresh matching reference
confirms adoption, not physical arrival. Default `gello_mode=false` retains the
existing joint-impedance behavior described below.

Joint impedance, used directly by the point controller and by the combined
controller, is:

```text
tau_raw = Kq (q_ref - q) + Dq (dq_ref - dq) + coriolis_scale c(q,dq)
tau_abs = clamp(tau_raw, -effort_limit, effort_limit)
tau     = tau_previous + clamp(tau_abs - tau_previous,
                               -effort_rate_limit dt,
                                effort_rate_limit dt)
```

Joint angles are radians, angular rates are radians/second, effort is N·m, and
the rate limit is N·m/second. Gravity is never added: Franka effort commands
are additional torque on top of the robot's internal gravity compensation.
The gravity controller writes exactly seven zeros in free-teach mode. In
explicit hold mode it uses the same bounded PD law with zero reference velocity
and no Coriolis term. Wrench diagnostics retain the actual update timestamp;
the publisher discards snapshots that change while being copied.

### Teaching handoff contract

`SetTeachingMode` queues a monotonically increasing nonzero `request_id` and
`hold` flag. Service acceptance is not confirmation of hold. The realtime loop
latches measured q on entry to hold and publishes `TeachingState` with the
applied request ID, update timestamp, q, dq and actual `hold_q`. The backend
requires a fresh valid matching acknowledgement and a settled measured state
before stopping the teach controller. Duplicate requests do not relatch q;
conflicting or older IDs are rejected.

`start_in_hold: true` makes the same plugin a dedicated hold controller. It
latches measured q on each activation and refuses requests to enter free teach.
Hold stiffness, damping, effort and effort-rate limits are configured through
`hold_k_gains`, `hold_d_gains`, `hold_effort_limits` and
`hold_effort_rate_limits`; stiffness and damping must be strictly positive.
Hold persists when the backend disconnects until explicit controller recovery.

Robot Teaching stages hold in the active teach controller, confirms it, then
strictly switches to the dedicated hold controller and confirms its measured
target. Trajectory takeover uses JTC with `open_loop_control: false` and
`set_last_command_interface_value_as_state_on_activation: false`, plus fresh
feedback confirming the new reference starts at measured q. These handoffs
never activate two effort controllers on one arm. Zero additional effort and
PD hold are not certified safety states or collision guarantees.

The combined controller samples the external joint plan and then integrates:

```text
Mx delta_x_ddot + Dx delta_x_dot + Kx delta_x
    = S (wrench_measured - wrench_reference)
J_hash   = J^T (J J^T + lambda^2 I)^-1
delta_q  = J_hash delta_x
delta_dq = J_hash delta_x_dot
q_ref    = q_plan + delta_q
dq_ref   = dq_plan + delta_dq
```

Cartesian translation uses metres, metres/second, metres/second² and newtons;
rotation uses radians, radians/second, radians/second² and N·m. `S` is the six
Boolean `selected_axes` entries in x/y/z/roll/pitch/yaw order. The Jacobian is
Franka's current zero Jacobian for `kEndEffector`; this is a bounded local
correction, not global IK.

Per update, the visible order is: frame-validated desired-wrench timeout to
zero; wrench error; deadband; selected-axis masking; first-order filtering;
semi-implicit acceleration/velocity/offset integration; Cartesian clamps and
back-calculation; damped least-squares mapping; joint correction clamps;
nominal-plus-correction composition; joint impedance; absolute effort clamp;
effort-rate clamp. Translation, rotation, joint correction, and effort limits
together define the deviation envelope. A deployment must enlarge collision
margins by that envelope before selecting this plugin.

## Upstream trajectory authority and Lia hold behavior

Trajectory acceptance, joint canonicalization, interpolation, header stamps,
partial goals, tolerances, replacement/preemption, cancellation, result codes,
feedback, and hold are exactly the installed JTC 2.53.1 behavior. Configure
them with its standard `joints`, `command_interfaces`, `state_interfaces`,
`interpolation_method`, `allow_partial_joints_goal`, `allow_integration_in_goal_trajectories`,
`cmd_timeout`, `constraints.*`, `state_publish_rate`, and
`action_monitor_rate` parameters. Lia defines no parallel versions of those
parameters and no package-local `trajectory.cpp`.

The explicit extension watches the upstream `rt_is_holding_` transition.
Cancellation or an upstream tolerance abort clears accumulated admittance once
when JTC enters hold; the next reference is the desired hold state produced by
JTC. Deactivation and Lia-fatal errors also clear compliance state, while only
Lia-fatal errors return controller error with seven neutral efforts.

The optional desired wrench must use exactly `wrench_frame`. Malformed or
wrong-frame messages preserve the last accepted command. After
`wrench_reference_timeout`, reference wrench becomes zero without stopping the
joint trajectory. Activation seeds the wrench filter from the first finite
measurement and clears commands and goals from prior activations.

## Configuration and neutral behavior

Generated parameter schemas in `config/` describe only Lia-owned behavior.
The combined plugin inherits JTC's generated schema for standard trajectory
configuration. Fixed dimensions are seven for Lia joint-control vectors and
six for Cartesian vectors. Configuration rejects invalid identity/frame
values, non-canonical combined-controller joints, non-finite values, wrong
dimensions, non-positive mass, damping, limits or timeouts, negative
stiffness, and non-positive pseudoinverse damping. Lia parameters are copied
once during configuration; online Lia gain changes are intentionally
unsupported.

Every update rejects a non-positive or excessive period, non-increasing
controller time, non-finite joint/wrench/model data, failed semantic access,
or non-finite math. Every fatal path writes seven zeros before returning
`ERROR`. Deactivation, cleanup, and lifecycle error also write zero, release
semantic interfaces, clear mailboxes/goals, and prevent stale replay.

## Verification

The mandatory tests use synthetic loaned interfaces and a deterministic fake
Franka semantic model. With the existing Pixi/ROS installation, from the repository root:

```bash
pixi run --locked ros-sim-build
pixi run --locked ros-sim-controller-check
```

The existing overlay must already contain the retained Franka packages and
libfranka 0.20.4. Tests cover realtime hold acknowledgements, duplicate requests,
measured-q activation, torque bounds, and actual JTC takeover without a new goal.

## Optional physical FR3 gate

Physical validation is not part of these tests. A complete Workbench teaching workflow is not implemented. Physical use needs
a deployment-owned controller handoff and measured-state acknowledgements;
the controller tests alone do not establish that integration. Inspect the robot address,
workcell clearance, E-stop, brakes, operator control, collision thresholds and
both arms' effort ownership before physical validation.

Limitations are deliberate: the combined plugin is coupled to the documented
protected layout of JTC 2.53.1; no Cartesian pose command, TF, MoveIt or IK
service, null-space policy, collision checking, online Lia gain changes, or
claim that the local admittance envelope is globally collision-free is added.

### Streaming joint impedance

`streaming_mode=true` enables the target transport from commit `6100469d` and is
mutually exclusive with `gello_mode`. The default non-streaming and GELLO paths remain available.
Commands use `~/stream_command` (`lia_interfaces/ArmCommand`), holds/resumes use
`~/set_hold` (`SetArmHold`), and `~/stream_state` (`ArmControlState`) confirms realtime application.
A service response only queues a request. Each transition requires a newer control ID;
commands must match it and carry increasing nonzero sequence numbers, valid timestamps and ordered joints.

Each new target ramps from the last applied reference, with duration clamped between
`interpolation_min_s=0.001` and `interpolation_max_s=0.02`. Reference velocity is published
for diagnostics but the impedance damping term uses zero desired velocity. Existing effort
and effort-rate limits apply. A `command_timeout` lapse latches measured-position hold;
a new resume identity is required. State publication defaults to 200 Hz.
The EXPO `left_streaming_controller` profile uses K=[600,600,600,600,250,150,50],
D=[30,30,30,25,25,25,15], and zero Coriolis scale, independently of the GELLO profile.

`~/joint_goal` (`lia_interfaces/ArmGoal`) is a separate bounded-goal input, advertised
only when seven finite `goal_position_lower` and `goal_position_upper` limits are configured.
Its nested `target` uses the same joint order, timestamp, control ID and sequence contract
as `ArmCommand`; the two inputs share the sequence fence. `velocity_limit` must be positive
and no greater than `goal_velocity_limit` (default 1 rad/s). There is no fallback to the
legacy position stream when this endpoint is absent.

For these goals, a fixed-size, local [Ruckig](https://github.com/pantor/ruckig) generator
advances the reference each realtime period from its previous position, velocity and
acceleration. Retargeting preserves that state. `goal_acceleration_limit=2 rad/s²` and
`goal_jerk_limit=20 rad/s³` bound the derivatives; each newly calculated path must stay
within the configured joint bounds. The generated velocity enters the impedance damping
term and is published with the generated position. A reference-to-measured error above
`goal_tracking_error=0.25 rad` immediately latches measured-position hold, as does an
invalid generated path. Further goals require an explicit new resume identity.
The command watchdog, effort limits and effort-rate limits also apply to this input.
Legacy `ArmCommand` interpolation and its zero desired velocity retain their existing behavior.

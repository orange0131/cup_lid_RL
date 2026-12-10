# Lia Interfaces

Shared ROS 2 interfaces for Lia controllers and perception services.
`SkillExecution` and `HandCommand` are retained message definitions; they do not
provide a running skill framework or device server.

Teaching controller handshake:

- `SetTeachingMode` requests free teach or measured-position hold with a nonzero,
  monotonically increasing request ID. `accepted` only acknowledges queuing.
- `TeachingState` acknowledges the request after the realtime update and carries
  the actual update timestamp, validity, joint names, measured q/dq and latched
  hold q. A client must match the request ID and validate freshness and settled
  feedback before completing a handoff. See the
  [controller contract](../lia_franka_controllers/README.md#teaching-handoff-contract).

Actions:

- `SkillExecution`: generic skill-layer action with JSON parameters.
- `HandCommand`: generic hand capability action using skill/profile names.
- `SegmentByText` and `SegmentInstancesByText`: single/multiple-instance text-prompt segmentation used by SAM3.
- `EstimateObjectPose`: mask/depth or model-based pose-estimation action using
  standard `vision_msgs/Detection3DArray` results.

## Motion interfaces

Motion planning and execution use upstream MoveIt interfaces. This package no
longer defines custom motion actions and does not depend on `moveit_msgs`.

- Planning: `moveit_msgs/action/MoveGroup` with `plan_only=true`, or
  `moveit_msgs/srv/GetMotionPlan`.
- Seeded IK: `moveit_msgs/srv/GetPositionIK`; the seed belongs in
  `ik_request.robot_state` and does not replace the planning start state.
- Whole-trajectory execution: `moveit_msgs/action/ExecuteTrajectory`, or the
  controller's `control_msgs/action/FollowJointTrajectory`.

See [lia_moveit](../lia_moveit/README.md) for ROS endpoints and configuration.
Current Lia FK/IK and empty-world planning use independent clients in
`lia_robots.planning`; whole-trajectory execution is not part of its Embodiment
interface. Message availability does not restore old task execution or Workbench.

# Lia Simple Pose Estimation

Simple `EstimateObjectPose` action server for objects segmented in RGB-D images.

The server subscribes to registered depth and `CameraInfo`, receives a
segmentation mask in each action goal, projects masked depth pixels into 3D, and
returns one standard `vision_msgs/Detection3D` inside a
`vision_msgs/Detection3DArray`. The detection pose is the robust object center
with a fixed identity orientation. Its `id`, class and score are propagated
from the input `Detection2D`; `object_size_xyz` configures the fixed 3D bounding
box and defaults to `[0.03, 0.03, 0.03]` metres. It replaces the older
runtime composition where one node published a mask-depth object-center topic
and a second node bridged that topic into `EstimateObjectPose`.

Each successful action also publishes the same `Detection3DArray` on
`pose_estimation/output`, matching the output message type of
[Isaac ROS FoundationPose](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_pose_estimation/isaac_ros_foundationpose/index.html#foundationpose-node).
The inputs remain mask/depth based; FoundationPose does not need to implement
the Lia action. The `output_topic` parameter selects the output name, or remap
the relative topic at launch. Subscribers can consume either estimator after
remapping their outputs to the same topic.

One successful goal produces one message; this node does not continuously track
the object. Failed or canceled goals publish no detection. Output QoS is reliable,
volatile, keep-last 10; subscribers must not request transient-local durability.
No previous detection is replayed to late subscribers. All detection headers
retain the observation timestamp and resolved target frame from the action result.
Consumers must use `header.frame_id` and check observation age, especially when
switching between estimators. Stop the old producer before assigning the same
output topic to another estimator.

Output format compatibility does not imply equivalent geometry: the simple
estimator supplies a visible-surface center, a placeholder orientation and a
configured fixed box, not a fitted OBB or a model-based 6D object pose.

Runtime topics, frames, action names, and estimator tuning belong in
`config/simple_pose_estimation.yaml`. Select a complete ROS parameter file with
`params_file:=...`; override `use_sim_time`, `depth_image_topic`, and
`camera_info_topic` directly through launch arguments. Only nonempty arguments
override the selected file, so omitted arguments preserve its values.
`use_sim_time` is a boolean and topic arguments remain strings. Runtime
directories do not need a manually maintained parameter file.

The mask timestamp selects the closest depth frame from a bounded history
(`depth_cache_size=120`). `max_sensor_time_offset_sec=0.1` controls pairing;
`max_observation_age_sec=5.0` bounds observation age. Tune both the cache and age
limit to the camera rate and SAM3 inference latency. Missing, zero, stale, or
mismatched capture timestamps fail instead of combining unrelated observations.
TF lookup and result headers use the mask capture time, not the completion time.

When ROS time moves backwards or its source changes, the estimator clears its
dynamic TF history while retaining static calibration. This lets the external
service remain running across simulation resets; moving arm and wrist-camera
frames still require new dynamic transforms. The service owns this cache and
listens to the ROS clock independently of any evaluation framework's reset call.

Depth must be registered to the mask's color optical frame, with matching image
and CameraInfo dimensions. `16UC1` uses `depth_unit_scale` (default 0.001);
`32FC1` is already in meters. Invalid intrinsics and nonfinite depth are rejected.
The center is computed from visible depth pixels; identity orientation is a
placeholder, not an estimated object orientation.

```bash
ros2 launch lia_simple_pose_estimation simple_pose_estimation.launch.py
ros2 run lia_simple_pose_estimation estimate-pose-from-segment lemon --target-frame lia_root
```

Inspect the shared output:

```bash
ros2 topic echo /pose_estimation/output vision_msgs/msg/Detection3DArray
```

To change the topic, set `output_topic` in your ROS parameter YAML and launch
with `params_file:=/absolute/path/simple_pose_estimation.yaml`.

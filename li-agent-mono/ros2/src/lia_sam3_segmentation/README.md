# Lia SAM3

This package wraps SAM3 as a ROS 2 action server instead of embedding model
loading directly inside a manipulation action server.

Default action servers:

```text
/lia/cut/perception/sam3_segment_by_text
/lia/cut/perception/sam3_segment_instances_by_text
```

Interface:

```text
lia_interfaces/action/SegmentByText
lia_interfaces/action/SegmentInstancesByText
```

Design notes:

- Heavy SAM3 dependencies are imported lazily on the first action request.
- The server subscribes with sensor-data QoS and segments a fresh color image after model loading.
- Each successful single-instance action also publishes the selected mask on
  `mask_image_topic`, which is useful for inspection while the pose estimator
  consumes masks through the `EstimateObjectPose` action goal.
- `SegmentByText` preserves its largest-mask behavior for existing consumers.
  `SegmentInstancesByText` returns every non-empty mask and matching detection;
  it does not apply task-specific candidate ranking.
- The action name is configured by the `action_name` parameter so other capabilities
  can reuse this package under a different namespace.
- Model setup belongs in the selected runtime: Pixi and Docker each provide an independent Humble environment.
- The lemon grasp package should consume this action server rather than importing SAM3 directly.

Run:

```bash
ros2 launch lia_sam3_segmentation sam3.launch.py
```

For manual debugging, prefer the compact summary client instead of
`ros2 action send_goal`, because the raw action result includes the full
`sensor_msgs/Image.data` mask:

```bash
ros2 run lia_sam3_segmentation sam3-segment-summary lemon --confidence 0.5
```

Model configuration belongs in:

```text
ros2/src/lia_sam3_segmentation/config/sam3.yaml
```

The launch file accepts `use_sim_time`, `color_image_topic`, and
`model_checkpoint_path` overrides. Only nonempty arguments override the selected
parameter file; omitted arguments preserve its values. `use_sim_time` is a
boolean, while topic and checkpoint arguments remain strings.

Keep machine-specific weight paths in `LIA_SAM3_CHECKPOINT`, or pass
`model_checkpoint_path:=/absolute/path/sam3.pt`. The environment is used when
the effective checkpoint parameter is empty. A different ROS parameter YAML
can still be selected with `params_file:=...` for model configuration and tuning.
Runtime directories do not need a manually maintained parameter file.

Both actions share one model execution slot. Concurrent requests fail with
`error_code=30` (busy); retry after the active request finishes. Cancellation
is accepted while waiting or running inference and completes when the current
model call returns. Canceled requests do not publish masks.

`max_image_age_sec` defaults to 1 second; images need nonzero capture timestamps
from the same ROS clock. Results preserve that timestamp. The CLI separates
server/acceptance timeout (`--timeout-sec`, 10 seconds) from inference timeout
(`--result-timeout-sec`, 300 seconds). Result timeout requests cancellation.

The root Pixi `default` environment includes the `sam3` feature with torch,
torchvision and SAM3. Weights remain external; provide the configured checkpoint
or `LIA_SAM3_CHECKPOINT`. `pixi run --locked sam3-check` checks the runtime.
Unsupported explicit model-builder configuration paths fail visibly.

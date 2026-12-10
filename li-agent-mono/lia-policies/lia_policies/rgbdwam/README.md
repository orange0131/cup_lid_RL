# RGBD-WAM / Wuji DUET

`RgbdWamPolicy` adapts the deployed Stage B step 15000 checkpoint to Inspect. The package owns model inference, normalization and RGB history; it does not own a robot or simulator. The downloaded bundle supplies the frozen model implementation, VAEs, statistics and eight cached language embeddings.

The Workbench `rgbdwam` experiment composes this policy with an in-process Franka-Wuji embodiment using `get_observation()`. Only head RGB-D enters this checkpoint; all configured embodiment cameras and raw depth remain available in step recordings.

## Contract

- Input: aligned head RGB (`uint8`, HWC), finite nonnegative image-plane depth in metres, measured 16D state and a bundled instruction. Control runs at 30 Hz; camera acquisition need not match it.
- State/action order: left arm seven absolute joint positions in radians, left binary grasp, right arm seven absolute joint positions, right binary grasp.
- Hand values are exactly `0=open` and `1=grasp`.
- The runtime resizes and normalizes supplied depth, maintains RGB history at execution steps `t-16,t-12,t-8,t-4,t`, and defaults to 10 denoising steps. Missing startup history repeats the first observation. It predicts 32 actions. `replan_steps` selects a prefix, from 1 to 32; the experiment defaults to 24.
- There is no online LingBot refinement or depth smoothing. This follows the official PrismWAM deployment boundary, where the caller supplies metric depth. The Wuji checkpoint was trained on refined depth; using rendered Isaac depth does not establish equivalent task performance.
- Each Policy call updates the runtime once with the current execution-step observation, including while executing cached actions. An optional `prepare_observation(observation)` callable supplies model-specific fields. Camera frames may repeat across steps; frames arriving during inference do not advance model history. The Policy returns the next cached action and infers again when its prefix is exhausted. Reset clears the chunk and model history.

`BundleRuntime` expects `observation.images['head']`, `state['joint_position']`, `extra['depth_m']`, `extra['frame_index']`, `state_time`, and `image_times['head']`. The Policy assigns `frame_index` as the execution-step index starting at zero; it is not a camera frame number. Source timestamps are preserved without a fixed frame interval or RGB-to-state skew requirement. Unknown instructions, skipped execution-step indices and malformed model outputs raise errors.

## Integration status

The full-joint Wuji embodiment exposes 54 values under `state['joint_pos']`. The experiment owns the 54↔16 binary-hand proxy, editable open/grasp presets and measured-feedback hysteresis. Model history belongs to the runtime.

On each Policy call, the experiment reads `view.get_observation()` for current measured feedback and sensor samples. It selects the head RGB image and converts the configured numeric depth field to metres. The original observation retains all cameras, raw depth, timestamps and sample identities for recording. Isaac invalid depth pixels follow the official simulation convention: NaN/+infinity become 1.5 m, -infinity becomes zero, and finite depth is clipped to [0, 1.5] m; the stored raw depth is unchanged.

The embodiment owns acquisition and sensor freshness checks. The experiment creates no ROS subscriptions or image buffer. At 20 fps, successive control steps may use the same source image, preserving its identity. RGB and depth must be spatially aligned, have matching dimensions and share the optical frame; there is no additional fixed timestamp pairing threshold.

`head` defaults to `cam0`; `depth_key` defaults to `head_depth`. The experiment reuses an existing sensor under that key. Otherwise, `depth` supplies its sensor configuration, defaulting to `/cam0/depth/image_raw`, `32FC1` and the head camera dimensions. This configuration is passed to the embodiment. Real hardware must provide aligned depth and use its actual topic, encoding and freshness allowance. Cancellation still stops the embodiment during inference and fences subsequent command dispatch.

`client.py` implements the Inspect Policy; `runtime.py` provides the in-process `BundleRuntime`. There is no network server or extra wire protocol. Importing the Policy does not load Torch or the model bundle. The caller owns the runtime and calls `close()` after use. Loading a different frozen bundle requires a new process.

Policy and runtime tests use synthetic observations and a small fake model module, without Workbench, robot packages or GPU inference.

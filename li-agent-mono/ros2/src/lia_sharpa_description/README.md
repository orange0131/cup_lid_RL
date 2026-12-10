# lia_sharpa_description

Sharpa Wave (`wave_01`), 22 revolute joints and 33 links per hand.

## Official source

- Repository: https://github.com/sharpa-robotics/sharpa-urdf-usd-xml
- Pinned commit: `0d447b6889e6d993758169dfc0aa75ee9f6ad8d7`
- License: Apache-2.0; the official LICENSE.txt and NOTICE.txt are installed with the package.
- Original files: `../vendor/sharpa_description/`; `SOURCE.json` records the source revision and imported files.

Only the selected left/right bare-hand URDFs and referenced STL meshes are
imported. The vendor snapshot is unmodified and has `COLCON_IGNORE`; this Lia
package installs the required assets without building the upstream examples.
Raw URDFs are also installed under `share/lia_sharpa_description/upstream/` for auditing;
use the Xacro entrypoint below for ROS mesh resolution.

The Xacro macros preserve link geometry, mass/inertia, joint origins, axes,
limits and fixed sensor/fingertip frames. Changes are limited to wrapping the
model in a macro, adding an optional name prefix, rewriting mesh package URLs,
and omitting the MuJoCo-only compiler block when present. Mesh bytes are unchanged.
No Franka mounting transform, TCP, hand driver or ros2_control hardware interface
is invented by this package.

## Build and display

From the repository root, `pixi run --locked ros-build` builds this package. Enter the
Pixi environment again after building to load the overlay. In an activated
ROS 2 Humble environment:

```bash
ros2 launch lia_sharpa_description display.launch.py side:=left
ros2 launch lia_sharpa_description display.launch.py side:=right use_rviz:=false
xacro "$(ros2 pkg prefix lia_sharpa_description)/share/lia_sharpa_description/urdf/hand.urdf.xacro" side:=right prefix:=robot_a_
```

`display.launch.py` starts robot_state_publisher and joint_state_publisher
for a standalone model, plus optional RViz. The synthetic joint states are for
inspection only. A hardware bringup must use the actual hand's joint states.

## Full-robot composition

Include one or both macros in the owning robot's Xacro:

```xml
<xacro:include filename="$(find lia_sharpa_description)/urdf/left.xacro"/>
<xacro:include filename="$(find lia_sharpa_description)/urdf/right.xacro"/>
<xacro:sharpa_left_hand prefix="robot_a_"/>
<xacro:sharpa_right_hand prefix="robot_a_"/>
```

Unprefixed roots: `left_hand_C_MC / right_hand_C_MC`. All link/joint names receive `prefix`;
with an empty prefix the official names are retained. Attach these roots to
the arm's flange through the actual adapter geometry and measured fixed joints
in the full-robot description. Each standalone hand is a separate URDF tree;
including two macros requires connecting both roots to a common parent.
Real mounting offsets and task TCPs belong to that embodiment, not this hand package.

## Verification

The package tests expand both hands with a prefix, compare all URDF parameters
against the pinned originals, check every referenced installed STL, and parse
standalone and repeated-hand compositions with `check_urdf`.

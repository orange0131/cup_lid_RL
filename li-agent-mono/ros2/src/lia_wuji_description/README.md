# lia_wuji_description

Wuji Hand 2 **Beta 2**, 20 revolute joints and 31 links per hand, including five fingertip sensor frames. This is not the first-generation Wuji Hand or Hand 2 Beta 1.

## Official source

- Repository: https://github.com/wuji-technology/wuji-description
- Pinned commit: `4c1073d0a3ad1daaf6546d219db751d8448d3888`
- License: MIT; the official LICENSE is installed with the package.
- Original files: `../vendor/wuji_description/`; `SOURCE.json` records the source revision and imported files.

Only the selected left/right bare-hand URDFs and referenced STL meshes are
imported. The vendor snapshot is unmodified and has `COLCON_IGNORE`; this Lia
package installs the required assets without building the upstream examples.
Raw URDFs are also installed under `share/lia_wuji_description/upstream/` for auditing;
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
ros2 launch lia_wuji_description display.launch.py side:=left
ros2 launch lia_wuji_description display.launch.py side:=right use_rviz:=false
xacro "$(ros2 pkg prefix lia_wuji_description)/share/lia_wuji_description/urdf/hand.urdf.xacro" side:=right prefix:=robot_a_
```

`display.launch.py` starts robot_state_publisher and joint_state_publisher
for a standalone model, plus optional RViz. The synthetic joint states are for
inspection only. A hardware bringup must use the actual hand's joint states.

## Full-robot composition

Include one or both macros in the owning robot's Xacro:

```xml
<xacro:include filename="$(find lia_wuji_description)/urdf/left.xacro"/>
<xacro:include filename="$(find lia_wuji_description)/urdf/right.xacro"/>
<xacro:wuji_left_hand prefix="robot_a_"/>
<xacro:wuji_right_hand prefix="robot_a_"/>
```

Unprefixed roots: `l_wrist / r_wrist`. All link/joint names receive `prefix`;
with an empty prefix the official names are retained. Attach these roots to
the arm's flange through the actual adapter geometry and measured fixed joints
in the full-robot description. Each standalone hand is a separate URDF tree;
including two macros requires connecting both roots to a common parent.
Real mounting offsets and task TCPs belong to that embodiment, not this hand package.

## Verification

The package tests expand both hands with a prefix, compare all URDF parameters
against the pinned originals, check every referenced installed STL, and parse
standalone and repeated-hand compositions with `check_urdf`.

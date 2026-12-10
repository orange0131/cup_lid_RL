# Lia Robot Description

Robot assembly descriptions shared by Lia tasks. Each concrete assembly owns a
URDF/SRDF pair under `robots/` and composes shared geometry, semantics and control
descriptions. The launch file selects the assembly.

```text
lia_robot_description/
├── robots/
│   ├── lia_dual_fr3/             # default: no hands
│   ├── lia_dual_fr3_sharpa/      # official Sharpa Wave + reference mounting
│   └── lia_dual_fr3_wuji/        # official Hand 2 Beta 2 + uncalibrated mounting
├── urdf/
│   ├── dual_fr3.xacro           # shared base and arms
│   └── sharpa_mount.xacro       # shared flange/wrist geometry
├── srdf/dual_fr3.srdf.xacro     # shared arm groups and collision exclusions
├── ros2_control/
│   ├── franka_arm.ros2_control.xacro
│   └── single_fr3.urdf.xacro    # model for each real arm controller manager
├── config/dual_fr3_home_positions.yaml
├── meshes/
│   ├── dual_fr3/
│   └── sharpa_mounts/           # one copy shared by both sides
├── launch/description.launch.py
├── rviz/
└── tests/
```

`robots/` contains assembly entry points and their installation joints/TCPs.
The three assemblies include common files directly; shared files never include
an assembly from `robots/`. `urdf/` defines reusable geometry, `srdf/` defines
shared planning semantics, and `ros2_control/` describes hardware interfaces.
Controller settings and execution nodes belong to `lia_moveit`.

`config/` contains runtime values only. Source attribution belongs in this
README and the license/notice files. Official hand geometry is supplied by
`lia_sharpa_description` and `lia_wuji_description`.

## Select a model

```bash
ros2 launch lia_robot_description description.launch.py
ros2 launch lia_robot_description description.launch.py robot_model:=lia_dual_fr3_sharpa
ros2 launch lia_robot_description description.launch.py robot_model:=lia_dual_fr3_wuji
```

These launches publish `robot_description` and TF from incoming joint states;
they do not start robot drivers or invent hand joint states. The default remains
the original bare dual-FR3 model, including its original link/joint names,
mounting geometry and arm ros2_control interfaces. `hand:=true` remains the
legacy Franka-gripper option for that model only.

The common `lia_dual_fr3` macro never selects a Sharpa/Wuji hand. Each assembly
includes the corresponding `lia_sharpa_description` or `lia_wuji_description`
macros explicitly. No left/right hand-type selector is embedded in the common
Xacro. Installed model files are selected by `robot_model` in launch.

## Mounts and TCPs belong in the assembly Xacro

Sharpa mounting matches the previously reviewed LitChiMimic semantic asset:
FR3 link8 to the left flange is Rz(pi), to the right flange Rz(3*pi/2), then
flange-to-wrist Z=0.0005 m and wrist-to-palm Z=0.029 m. Flange/wrist mesh bytes
match the [official Sharpa repository](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/0d447b6889e6d993758169dfc0aa75ee9f6ad8d7/wave_01/left_sharpa_wave/meshes)
at commit `0d447b6889e6d993758169dfc0aa75ee9f6ad8d7`:
`wave_01/left_sharpa_wave/meshes/{flange_B.STL,wrist_B.STL,wrist_collision.STL}`.
The upstream right-side copies are byte-identical. Both sides use the shared
`urdf/sharpa_mount.xacro` geometry and `meshes/sharpa_mounts/` assets; installation
joints remain in the Sharpa assembly. `SHARPA_LICENSE.txt` and
`SHARPA_NOTICE.txt` accompany these assets.

**Wuji mounting is not calibrated.** Its two flange-to-wrist fixed joints use
zero translation and roll pi as reference poses for viewing. The rotation aligns
the Hand 2 wrist -Z direction with the outward FR3 flange +Z direction, so the
hands extend outside the forearms. Fill the measured transforms in
`robots/lia_dual_fr3_wuji/lia_dual_fr3_wuji.urdf.xacro` after measuring the
installation. The model currently omits any unmeasured mounting-adapter mesh.
Do not treat its current hand position as valid manipulation geometry.

Task TCPs are not known for either assembly. Add the measured fixed TCP
links/joints directly in the corresponding assembly Xacro; a hand root is not
assumed to be a grasp/contact TCP. These values are deliberately not launch
arguments. Shared arm macros remain reusable across the assemblies.

## MoveIt

```bash
ros2 launch lia_moveit moveit.launch.py robot_model:=lia_dual_fr3_sharpa use_fake_hardware:=true
```

Both MoveIt launch files accept the same `robot_model`, selecting URDF and SRDF
together. The arm planning groups and controller configuration remain the
existing left/right FR3v2 groups. Each hand assembly adds hand joint groups and
adjacent hand-link collision exclusions; it does not implement hand control or
provide a fully tuned hand collision matrix/grasp planner. Existing arm profile
TCPs still refer to FR3 link8 until you deliberately configure a measured tool TCP.

Fake hardware can display default hand joint states. Real dexterous-hand
assemblies require external measured joint states for arms and hands
(`external_joint_states:=true`). Hand drivers are separate packages under
`ros2/src/vendor/`; the description package does not start them.
Bare-arm tasks keep the original default launch behavior.

## Base frame convention

`lia_root` uses semantic axes: +X forward, +Y left, +Z up. The complete
mounting assembly rotates by pi around root Z, matching the corrected
`LitChiMimic/data/assets/robots/lychee_dual_fr3_dual_sharpa_semantic` asset
(`LYCHEE_DUAL_FR3_SHARPA_ASSET_MANIFEST.json`, `installation.semantic_root_joint`).
The shared arm geometry and support mesh match that asset. The Sharpa assembly
also retains its flange/wrist installation chain. The root name remains
`lia_root` for the existing TF and MoveIt interfaces.

Coordinates saved in the previous `lia_root` convention need the same
Rz(pi) transform: `(x, y, z)` becomes `(-x, -y, z)`; poses also require rotation
of their orientation. Calibration expressed in an arm-local frame such as
`left_fr3v2_link0` retains its values and composes through the corrected TF.

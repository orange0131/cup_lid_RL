"""Native GPU dynamics/rendering for a pinned imported LIBERO scene.

SDK imports occur after SimulationApp starts. No model runtime or benchmark
environment is imported. Source XML supplies poses, actuator constants and
cameras; initialization is the pinned task qpos, not policy ground truth.
"""

from pathlib import Path
import math
import xml.etree.ElementTree as ET
import numpy as np

from .control import (
    quaternion_matrix,
    quaternion_product,
    quaternion_rotvec,
    rotation_vector_matrix,
    servo,
)


class LiberoIsaac:
    def __init__(self, app, *, usd, source_xml, initial_state):
        import carb
        import omni.usd
        import omni.timeline
        from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf
        from isaacsim.asset.importer.utils import asset_utils
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor

        self.app, self.sim = app, SimulationManager
        omni.usd.get_context().open_stage(str(Path(usd).resolve()))
        self.stage = stage = omni.usd.get_context().get_stage()
        stage.GetDefaultPrim().GetVariantSets().GetVariantSet(
            "Physics"
        ).SetVariantSelection("physx")
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(1000000)
        self.rigid_paths = {
            p.GetName(): str(p.GetPath())
            for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        # Official converter preserves world joints but roots them on the body.
        # Isaac's official repair places each root on its fixed world joint.
        asset_utils.fix_articulation_root_for_fixed_base(stage)
        roots = [
            str(p.GetPath())
            for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        robot_root = next(p for p in roots if "/robot0_base/" in p)
        for p in stage.Traverse():
            if p.IsA(UsdPhysics.Joint):
                rel = UsdPhysics.Joint(p).GetBody0Rel()
                if [str(v) for v in rel.GetTargets()] == ["/base"]:
                    rel.ClearTargets(True)
        # Source table and rack have no joint: they are immutable world
        # geometry. An ordinary dynamic body attached by a maximal-coordinate
        # fixed constraint permits solver drift under gravity/contact.
        for name in ("table", "wine_rack_1_main"):
            UsdPhysics.RigidBodyAPI(
                stage.GetPrimAtPath(self.rigid_paths[name])
            ).CreateKinematicEnabledAttr(True)
            stage.GetPrimAtPath(
                self.rigid_paths[name] + "/PhysicsFixedJoint"
            ).SetActive(False)
        qpos = np.load(initial_state)["qpos"]
        joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
        self.names = [
            *[f"robot0_joint{i}" for i in range(1, 8)],
            "gripper0_finger_joint1",
            "gripper0_finger_joint2",
        ]
        for i, name in enumerate(self.names):
            # Legacy PhysX jointFriction is load-dependent, whereas source
            # frictionloss is an absolute effort. Use the explicit effort API.
            PhysxSchema.PhysxJointAPI.Apply(joints[name]).CreateJointFrictionAttr(0.0)
            state = PhysxSchema.JointStateAPI.Apply(
                joints[name], "angular" if i < 7 else "linear"
            )
            state.CreatePositionAttr(float(qpos[i]) * (180 / math.pi if i < 7 else 1.0))
            state.CreateVelocityAttr(0.0)
        self.objects = (
            "akita_black_bowl_1_main",
            "cream_cheese_1_main",
            "wine_bottle_1_main",
            "plate_1_main",
        )
        PhysxSchema.PhysxContactReportAPI.Apply(
            stage.GetPrimAtPath(self.rigid_paths[self.objects[0]])
        ).CreateThresholdAttr(0.0)
        for i, name in enumerate(self.objects):
            prim = stage.GetPrimAtPath(self.rigid_paths[name])
            pose = qpos[9 + 7 * i : 16 + 7 * i]
            transform = UsdGeom.Xformable(prim)
            transform.ClearXformOpOrder()
            transform.AddTranslateOp().Set(Gf.Vec3d(*map(float, pose[:3])))
            transform.AddOrientOp().Set(
                Gf.Quatf(float(pose[3]), Gf.Vec3f(*map(float, pose[4:])))
            )
        xml = ET.parse(source_xml)
        from .visuals import restore_cube_textures, restore_texture_origin

        localized = Path(usd).resolve().parents[2] / "localized.xml"
        self.visual_receipt = restore_cube_textures(
            stage, localized
        ) + restore_texture_origin(stage, localized)
        # LIBERO's training renderer exposes visual group 1, hiding collision
        # group 0 and debug sites. USD visibility does not disable physics.
        hidden_names = {
            e.get("name") for e in xml.findall(".//geom") if e.get("group", "0") != "1"
        }
        hidden_names.update(e.get("name") for e in xml.findall(".//site"))
        for prim in stage.Traverse():
            if prim.GetName() in hidden_names and prim.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(prim).MakeInvisible()
        self.cameras = {}
        self.camera_ops = {}
        for key, source_name in (
            ("agentview", "agentview"),
            ("wrist", "robot0_eye_in_hand"),
        ):
            element = xml.find(f'.//camera[@name="{source_name}"]')
            # Native GPU poses live in PhysX/Fabric. An imported nested USD
            # camera may inherit the rest pose; place it in world space and
            # attach explicitly to the measured hand before every capture.
            parent = "/base"
            path = parent + "/" + source_name
            camera = UsdGeom.Camera.Define(stage, path)
            local_position = np.array(list(map(float, element.get("pos").split())))
            translate = camera.AddTranslateOp()
            translate.Set(Gf.Vec3d(*map(float, local_position)))
            q = list(map(float, element.get("quat").split()))
            orient = camera.AddOrientOp()
            orient.Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
            self.camera_ops[key] = (translate, orient, local_position, np.asarray(q))
            fovy = float(element.get("fovy", 45))
            camera.CreateVerticalApertureAttr(20.0)
            camera.CreateHorizontalApertureAttr(20.0)
            camera.CreateFocalLengthAttr(10 / math.tan(math.radians(fovy) / 2))
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
            self.cameras[key] = CameraSensor(
                RtxCamera(path, tick_rate=0, reset_xform_op_properties=False),
                resolution=(256, 256),
                annotators=["rgb"],
            )
        # Source headlight: illumination is part of renderer migration, not a
        # geometry/initial-state change. Keep a receipt for visual differences.
        from pxr import UsdLux

        light = UsdLux.DomeLight.Define(stage, "/base/lia_light")
        light.CreateIntensityAttr(1000.0)
        carb.settings.get_settings().set_bool("/app/player/playSimulations", False)
        self.sim.setup_simulation(dt=0.002, device="cuda:0")
        self.timeline = omni.timeline.get_timeline_interface()
        self.timeline.play()
        self.sim.initialize_physics()
        if not self.sim.get_device().is_cuda or not self.sim.is_gpu_dynamics_enabled():
            raise RuntimeError("native GPU PhysX dynamics are required")
        self.robot = Articulation(paths=robot_root)
        if self.robot.mass_matrix_shape != (9, 9):
            raise RuntimeError(
                f"original fixed-base Panda became floating: {self.robot.mass_matrix_shape}"
            )
        if list(self.robot.dof_names) != self.names:
            raise RuntimeError(f"joint order mismatch: {self.robot.dof_names}")
        self.robot.set_dof_gains(stiffnesses=0.0, dampings=0.0)
        source_joints = {e.get("name"): e for e in xml.findall(".//joint")}
        friction = np.array(
            [float(source_joints[n].get("frictionloss", 0)) for n in self.names],
            np.float32,
        )[None]
        damping = np.array(
            [float(source_joints[n].get("damping", 0)) for n in self.names], np.float32
        )[None]
        self.robot.set_dof_friction_properties(
            static_frictions=friction,
            dynamic_frictions=friction,
            viscous_frictions=damping,
        )
        self.robot.set_dof_positions(np.asarray(qpos[:9], np.float32)[None])
        self.robot.set_dof_velocities(np.zeros((1, 9), np.float32))
        self.eef = RigidPrim(self.rigid_paths["gripper0_eef"])
        self.hand = RigidPrim(self.rigid_paths["robot0_right_hand"])
        self.bodies = RigidPrim([self.rigid_paths[n] for n in self.objects])
        self.bowl = RigidPrim(
            self.rigid_paths[self.objects[0]],
            contact_filter_paths=[self.rigid_paths[self.objects[3]]],
            max_contact_count=1024,
        )
        self.link_index = list(self.robot.link_names).index("gripper0_eef") - 1
        self.initial = np.asarray(qpos[:7], float)
        self.gripper_command = np.zeros(2)
        for _ in range(60):
            self.app.update()
        self.goal_position, self.goal_orientation = self.pose()

    def describe(self):
        from importlib.metadata import version

        return {
            "simulator": "Isaac Sim",
            "version": version("isaacsim"),
            "physics_device": str(self.sim.get_device()),
            "gpu_dynamics": self.sim.is_gpu_dynamics_enabled(),
            "physics_dt_s": 0.002,
            "control_dt_s": 0.05,
            "tensor_device": str(self.robot.get_dof_positions().device),
            "dof_names": self.names,
            "rigid_paths": self.rigid_paths,
            "visual_conversion": self.visual_receipt,
            "observation_frames": {
                "position": "gripper0_grip_site",
                "orientation": "robot0_right_hand",
                "quaternion": "source matrix branch -> axis-angle",
                "finger_units": "m, signed native coordinates",
            },
            "camera_attachment": "wrist from measured native hand pose, agentview source fixed world pose",
            "control": "original OSC world delta scales .05m/.5rad, effective armature inertia, absolute joint friction, gripper update each physics step",
        }

    def pose(self):
        positions, orientations = self.eef.get_world_poses()
        rotation = quaternion_matrix(orientations.numpy()[0])
        # The compiled source's gripper0_eef body already includes the
        # 97 mm offset; gripper0_grip_site is at that body's origin.
        return positions.numpy()[0], rotation

    def native_state(self):
        # Source proprioception deliberately combines the grip-site position
        # with robot0_right_hand orientation (single_arm.py eef_quat sensor).
        positions, orientations = self.hand.get_world_poses()
        p, rotation = self.pose()
        q = self.robot.get_dof_positions().numpy()[0].copy()
        body_p, body_q = self.bodies.get_world_poses()
        contact = self.bowl.get_contact_force_matrix(dt=0.002).numpy().copy()
        return {
            "time_s": self.sim.get_simulation_time(),
            "physics_steps": self.sim.get_num_physics_steps(),
            "libero_state": np.concatenate(
                (p, quaternion_rotvec(orientations.numpy()[0]), q[7:])
            ).astype(np.float32),
            "q": q,
            "qvel": self.robot.get_dof_velocities().numpy()[0].copy(),
            "object_names": list(self.objects),
            "object_positions": body_p.numpy().copy(),
            "object_orientations_wxyz": body_q.numpy().copy(),
            "bowl_plate_contact_force": contact,
        }

    def observation(self):
        # Completion of a render is explicit. Physics remains frozen during
        # capture and inference; a newly acquired frame is never relabeled
        # from a previous control interval.
        import omni.replicator.core as rep
        from pxr import Gf

        hand_positions, hand_orientations = self.hand.get_world_poses()
        hp, hq = hand_positions.numpy()[0], hand_orientations.numpy()[0]
        translate, orient, local_position, local_quaternion = self.camera_ops["wrist"]
        world_position = hp + quaternion_matrix(hq) @ local_position
        world_quaternion = quaternion_product(hq, local_quaternion)
        translate.Set(Gf.Vec3d(*map(float, world_position)))
        orient.Set(
            Gf.Quatf(
                float(world_quaternion[0]), Gf.Vec3f(*map(float, world_quaternion[1:]))
            )
        )
        before = self.sim.get_num_physics_steps()
        rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=False)
        if self.sim.get_num_physics_steps() != before:
            raise RuntimeError("synchronous rendering unexpectedly advanced physics")
        state = self.native_state()
        images, metadata = {}, {}
        for key, sensor in self.cameras.items():
            data, meta = sensor.get_data("rgb")
            if data is None or data.size == 0:
                raise RuntimeError(f"{key} camera has no native rendered image")
            images[key] = data.numpy()[..., :3].copy()
            metadata[key] = meta
        return {"state": state, "images": images, "camera_metadata": metadata}

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("finite seven-dimensional model action required")
        limited = np.clip(action, -1, 1)
        p, r = self.pose()
        self.goal_position = p + limited[:3] * 0.05
        self.goal_orientation = rotation_vector_matrix(limited[3:6] * 0.5) @ r
        samples = []
        for _ in range(25):
            # SingleArm.control calls grip_action at every physics substep;
            # only the arm's goal update is gated by the 20Hz policy step.
            self.gripper_command = np.clip(
                self.gripper_command
                + np.array([-1.0, 1.0]) * 0.01 * np.sign(limited[6]),
                -1,
                1,
            )
            targets = np.array([0.02, -0.02]) + self.gripper_command * 0.02
            p, r = self.pose()
            q = self.robot.get_dof_positions().numpy()[0]
            v = self.robot.get_dof_velocities().numpy()[0]
            jac = (
                self.robot.get_jacobian_matrices()
                .numpy()[0, self.link_index, :, :7]
                .copy()
            )
            mass = self.robot.get_mass_matrices().numpy()[0, :7, :7]
            # PhysX's reported rigid-link mass matrix excludes joint armature.
            # robosuite's qM includes it; use the same effective inertia in OSC.
            mass += np.diag(self.robot.get_dof_armatures().numpy()[0, :7])
            compensation = self.robot.get_dof_gravity_compensation_forces().numpy()[
                0, :7
            ]
            compensation += self.robot.get_dof_coriolis_and_centrifugal_compensation_forces().numpy()[
                0, :7
            ]
            efforts = np.concatenate(
                (
                    servo(
                        q[:7],
                        v[:7],
                        self.initial,
                        mass,
                        jac,
                        p,
                        r,
                        self.goal_position,
                        self.goal_orientation,
                        compensation,
                    ),
                    np.clip(1000 * (targets - q[7:]), -20, 20),
                )
            )
            self.robot.set_dof_efforts(efforts.astype(np.float32)[None])
            self.sim.step(steps=1)
            samples.append(
                {**self.native_state(), "command_efforts": efforts.astype(np.float32)}
            )
        self.app.update()
        return {
            "observation": self.observation(),
            "samples": samples,
            "applied_action": limited.astype(np.float32),
        }

    def close(self):
        self.robot.set_dof_efforts(np.zeros((1, 9), np.float32))
        self.timeline.stop()

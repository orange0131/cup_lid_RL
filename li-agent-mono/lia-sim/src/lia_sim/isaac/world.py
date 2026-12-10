"""Author scene fixtures and objects independently of robot integrations."""

from dataclasses import asdict
import json
import random

import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics, UsdShade


class World:
    def __init__(self, config, output):
        self.config, self.output = config, output
        self.sources = {}
        self.transforms = {}
        self.stage = None

    def prepare(self):
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        for entity in self.config.entities:
            if entity.kind == "urdf":
                destination = self.output / "scene-assets" / entity.name
                destination.mkdir(parents=True, exist_ok=True)
                self.sources[entity.name] = URDFImporter(
                    URDFImporterConfig(
                        urdf_path=entity.asset,
                        usd_path=str(destination),
                        fix_base=not entity.dynamic,
                        merge_fixed_joints=False,
                    )
                ).import_urdf()

    def populate(self, seed):
        self.stage = stage_utils.create_new_stage()
        stage_utils.set_stage_units(meters_per_unit=1.0)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        root = UsdGeom.Xform.Define(self.stage, "/World")
        self.stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.Xform.Define(self.stage, "/World/Scene")
        for entity in self.config.entities:
            self._entity(entity)
        UsdLux.DomeLight.Define(self.stage, "/World/light").CreateIntensityAttr(
            self.config.light_intensity
        )
        self.reset(seed)
        return self.stage

    def _entity(self, entity):
        path = "/World/Scene/" + entity.name
        if entity.kind in {"urdf", "usd"}:
            geometry = UsdGeom.Xform.Define(self.stage, path)
            prim = geometry.GetPrim()
            prim.GetReferences().AddReference(
                self.sources.get(entity.name, entity.asset)
            )
            if entity.kind == "urdf":
                prim.GetVariantSets().GetVariantSet("Physics").SetVariantSelection(
                    "physx"
                )
        elif entity.kind == "box":
            geometry = UsdGeom.Cube.Define(self.stage, path)
            geometry.CreateSizeAttr(1.0)
            geometry.AddScaleOp().Set(Gf.Vec3f(*entity.size))
            geometry.CreateDisplayColorAttr([Gf.Vec3f(*entity.color)])
        else:
            import tinyobjloader

            reader = tinyobjloader.ObjReader()
            if not reader.ParseFromFile(entity.asset):
                raise ValueError(reader.Error())
            points = np.array(reader.GetAttrib().vertices).reshape(-1, 3)
            points -= (points.min(0) + points.max(0)) / 2
            if entity.mesh_up_axis == "Y":
                points = points[:, [0, 2, 1]] * np.array([1, -1, 1])
            points *= np.array(entity.size)
            indices = [
                index.vertex_index
                for shape in reader.GetShapes()
                for index in shape.mesh.indices
            ]
            geometry = UsdGeom.Mesh.Define(self.stage, path)
            geometry.CreatePointsAttr(points.tolist())
            geometry.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
            geometry.CreateFaceVertexIndicesAttr(indices)
            geometry.CreateSubdivisionSchemeAttr("none")
            geometry.CreateDisplayColorAttr([Gf.Vec3f(*entity.color)])
        prim = geometry.GetPrim()
        # Existing referenced USDs own their body/collider schemas. Primitive
        # objects receive them here; arbitrary assemblies must not gain nested bodies.
        if entity.kind in {"obj", "box"}:
            if entity.dynamic:
                UsdPhysics.RigidBodyAPI.Apply(prim)
                UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(entity.mass_kg)
            if entity.collision:
                UsdPhysics.CollisionAPI.Apply(prim)
                if entity.kind == "obj":
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                        "convexHull"
                    )
                collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                collision.CreateRestOffsetAttr(0.0)
                collision.CreateContactOffsetAttr(0.001)
                material = UsdShade.Material.Define(self.stage, path + "Material")
                physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
                physics.CreateStaticFrictionAttr(entity.friction)
                physics.CreateDynamicFrictionAttr(entity.friction)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material, materialPurpose="physics"
                )
        xform = UsdGeom.Xformable(prim)
        local_ops = xform.GetOrderedXformOps()
        translation = xform.AddTranslateOp(opSuffix="scenePose")
        orientation = xform.AddOrientOp(opSuffix="scenePose")
        # Scene placement precedes local asset transforms, including box scale.
        xform.SetXformOpOrder([translation, orientation, *local_ops])
        quaternion = entity.orientation_wxyz
        orientation.Set(Gf.Quatf(quaternion[0], Gf.Vec3f(*quaternion[1:])))
        self.transforms[entity.name] = translation
        if entity.semantic_label:
            from isaacsim.core.experimental.utils.semantics import add_labels

            add_labels(prim, labels=[entity.semantic_label])

    def reset(self, seed):
        rng = random.Random(seed)
        positions = {}
        for entity in self.config.entities:
            position = [
                value + rng.uniform(*limits)
                for value, limits in zip(
                    entity.position, entity.position_range, strict=True
                )
            ]
            self.transforms[entity.name].Set(Gf.Vec3d(*position))
            positions[entity.name] = position
        (self.output / "episode.json").write_text(
            json.dumps(
                {
                    "scene": self.config.name,
                    "seed": seed,
                    "initial_positions_m": positions,
                },
                indent=2,
            )
        )
        (self.output / "world.json").write_text(
            json.dumps(asdict(self.config), indent=2)
        )

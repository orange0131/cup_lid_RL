"""Author the fixed assembly through NVIDIA's importer and USD schemas."""

import json
import math
import xml.etree.ElementTree as ET

import numpy as np
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
from pxr import PhysxSchema, UsdPhysics


def prepare(output, runtime, config):
    config.update(physics_hz=runtime.physics_hz, camera_hz=runtime.camera_hz)
    asset = config["robot_path"]
    output.mkdir(parents=True, exist_ok=True)
    options = URDFImporterConfig(
        urdf_path=asset,
        usd_path=str(output / "model"),
        fix_base=True,
        merge_fixed_joints=False,
        allow_self_collision=config["self_collision"],
    )
    imported = URDFImporter(options).import_urdf()
    return imported, config


def populate(
    stage,
    imported,
    config,
    output,
    prim_path,
    *,
    disable_hand_contact=False,
    solver_iterations=None,
    mimic_compliance=None,
):
    asset = config["robot_path"]
    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(imported)
    prim.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
    joints = {
        p.GetName(): p
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.RevoluteJoint)
        and str(p.GetPath()).startswith(prim_path + "/")
    }
    urdf_joints = ET.parse(asset).getroot().findall("joint")
    independent = {
        j.get("name")
        for j in urdf_joints
        if j.get("type") == "revolute" and j.find("mimic") is None
    }
    if (
        len(independent) != len(config["joints"])
        or independent != {j["name"] for j in config["joints"]}
        or len(joints) != len(config["joints"]) + len(config["mimics"])
    ):
        raise ValueError(
            "Imported joint set does not match the fixed assembly contract"
        )
    limits = {}
    velocity_limits = {}
    urdf_by_name = {joint.get("name"): joint for joint in urdf_joints}
    for item in config["joints"]:
        prim = joints[item["name"]]
        joint = UsdPhysics.RevoluteJoint(prim)
        imported_limits = [
            math.radians(joint.GetLowerLimitAttr().Get()),
            math.radians(joint.GetUpperLimitAttr().Get()),
        ]
        if not np.allclose(imported_limits, [item["lower"], item["upper"]], atol=1e-6):
            raise ValueError(
                f"Imported limits differ: {item['name']}: {imported_limits}"
            )
        limits[item["name"]] = imported_limits
        velocity = float(urdf_by_name[item["name"]].find("limit").get("velocity"))
        PhysxSchema.PhysxJointAPI.Apply(prim).CreateMaxJointVelocityAttr(
            math.degrees(velocity)
        )
        velocity_limits[item["name"]] = velocity
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(item["kp"] * math.pi / 180)
        drive.CreateDampingAttr(item["kd"] * math.pi / 180)
        drive.CreateMaxForceAttr(item["effort_limit"])
        drive.CreateTargetPositionAttr(math.degrees(item["initial"]))
        state = PhysxSchema.JointStateAPI.Apply(prim, "angular")
        state.CreatePositionAttr(math.degrees(item["initial"]))
        state.CreateVelocityAttr(0)
    for p in stage.Traverse():
        if str(p.GetPath()).startswith(prim_path + "/") and p.HasAPI(
            UsdPhysics.RigidBodyAPI
        ):
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(
                config["gravity_compensation"]
            )
    mimics = {}
    for joint in urdf_joints:
        mimic = joint.find("mimic")
        if mimic is not None:
            prim = joints[joint.attrib["name"]]
            # The 6.1 importer preserves Newton mimic data; author its PhysX equivalent.
            # Keep one native constraint definition when selecting the PhysX backend.
            prim.RemoveAPI("NewtonMimicAPI")
            if prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
                prim.RemoveAPI(UsdPhysics.DriveAPI, "angular")
            api = PhysxSchema.PhysxMimicJointAPI.Apply(prim, "rotX")
            api.CreateReferenceJointRel().SetTargets(
                [joints[mimic.attrib["joint"]].GetPath()]
            )
            api.CreateGearingAttr(-float(mimic.get("multiplier", "1")))
            api.CreateOffsetAttr(-math.degrees(float(mimic.get("offset", "0"))))
            if mimic_compliance is not None:
                api.CreateNaturalFrequencyAttr(mimic_compliance[0])
                api.CreateDampingRatioAttr(mimic_compliance[1])
            mimics[joint.get("name")] = {
                "reference": str(api.GetReferenceJointRel().GetTargets()[0]),
                "gearing": api.GetGearingAttr().Get(),
                "offset_degrees": api.GetOffsetAttr().Get(),
                "native_schema": "PhysxMimicJointAPI:rotX",
                # Read the actual resolved PhysX attributes even for the hard
                # default; the fixture argument alone is not native evidence.
                "native_compliance": {
                    "natural_frequency_per_s": api.GetNaturalFrequencyAttr().Get(),
                    "damping_ratio": api.GetDampingRatioAttr().Get(),
                },
                "compliance": None
                if mimic_compliance is None
                else {
                    "natural_frequency": api.GetNaturalFrequencyAttr().Get(),
                    "damping_ratio": api.GetDampingRatioAttr().Get(),
                },
            }
    disabled_hand_contact = []
    hand_links = {}
    for name, root_link in config["hand_roots"].items():
        links = {root_link}
        while True:
            children = {
                joint.find("child").get("link")
                for joint in urdf_joints
                if joint.find("parent").get("link") in links
            }
            if children <= links:
                break
            links.update(children)
        hand_links[name] = links
    if disable_hand_contact:
        for prim in list(stage.Traverse()):
            if prim.IsInstance() and any(
                links.intersection(str(prim.GetPath()).split("/"))
                for links in hand_links.values()
            ):
                # Instance proxies cannot receive per-shape collision overrides.
                prim.SetInstanceable(False)
    for prim in stage.Traverse():
        if (
            disable_hand_contact
            and prim.HasAPI(UsdPhysics.CollisionAPI)
            and any(
                links.intersection(str(prim.GetPath()).split("/"))
                for links in hand_links.values()
            )
        ):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            disabled_hand_contact.append(str(prim.GetPath()))
    if disable_hand_contact and not all(
        any(links.intersection(path.split("/")) for path in disabled_hand_contact)
        for links in hand_links.values()
    ):
        raise ValueError(
            "Hand-contact fixture must identify collision shapes on both hands"
        )
    roots = [
        str(p.GetPath())
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    robot_roots = [p for p in roots if p.startswith(prim_path + "/")]
    if len(robot_roots) != 1:
        raise RuntimeError(f"Expected one robot articulation: {robot_roots}")
    articulation = PhysxSchema.PhysxArticulationAPI.Apply(
        stage.GetPrimAtPath(robot_roots[0])
    )
    if solver_iterations is not None:
        articulation.CreateSolverPositionIterationCountAttr(solver_iterations[0])
        articulation.CreateSolverVelocityIterationCountAttr(solver_iterations[1])
    report = {
        "articulation": robot_roots[0],
        "joints": {n: str(p.GetPath()) for n, p in joints.items()},
        "independent_joint_count": len(independent),
        "limits_rad": limits,
        "velocity_limits_rad_s": velocity_limits,
        "mimics": mimics,
        "config": config,
        "hand_contact_enabled": not disable_hand_contact,
        "disabled_hand_contact_prims": disabled_hand_contact,
        "solver_iterations": {
            "position": articulation.GetSolverPositionIterationCountAttr().Get(),
            "velocity": articulation.GetSolverVelocityIterationCountAttr().Get(),
            "explicit_fixture": solver_iterations is not None,
        },
        "mimic_compliance_fixture": mimic_compliance,
    }
    (output / "scene.json").write_text(json.dumps(report, indent=2))
    stage.GetRootLayer().Export(str(output / "scene.usda"))
    return robot_roots[0]

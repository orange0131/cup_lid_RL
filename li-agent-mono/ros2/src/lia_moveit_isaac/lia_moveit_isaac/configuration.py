"""Prepare the installed Isaac workcell model and reuse official MoveIt configuration."""

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def _xyz(element, name, default="0 0 0"):
    values = np.array([float(x) for x in element.get(name, default).split()])
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid {name}: {values}")
    return values


def _semantic(robot):
    import xacro

    # Reuse the established arm rules, not the default arm-only URDF assembly.
    semantic_path = (
        Path(get_package_share_directory("lia_robot_description"))
        / "robots/lia_dual_fr3/lia_dual_fr3.srdf.xacro"
    )
    srdf = ET.fromstring(
        xacro.process_file(str(semantic_path), mappings={"hand": "false"}).toxml()
    )
    srdf.set("name", robot.get("name"))
    links = {link.get("name") for link in robot.findall("link")}
    collision_links = {
        link.get("name")
        for link in robot.findall("link")
        if link.find("collision") is not None
    }
    fixed = {name: name for name in links}

    def root(name):
        while fixed[name] != name:
            name = fixed[name]
        return name

    joints = robot.findall("joint")
    for joint in joints:
        if joint.get("type") == "fixed":
            fixed[root(joint.find("child").get("link"))] = root(
                joint.find("parent").get("link")
            )
    adjacent = {
        tuple(
            sorted(
                (root(j.find("parent").get("link")), root(j.find("child").get("link")))
            )
        )
        for j in joints
    }
    exclusions = {
        tuple(sorted((e.get("link1"), e.get("link2"))))
        for e in srdf.findall("disable_collisions")
    }
    for pair in exclusions:
        if not set(pair) <= links:
            raise ValueError(
                f"Semantic collision rule references missing links: {pair}"
            )
    for a in sorted(collision_links):
        for b in sorted(collision_links):
            if a >= b or (a, b) in exclusions:
                continue
            if root(a) == root(b) or tuple(sorted((root(a), root(b)))) in adjacent:
                ET.SubElement(
                    srdf,
                    "disable_collisions",
                    link1=a,
                    link2=b,
                    reason="Adjacent" if root(a) != root(b) else "FixedBody",
                )
    return ET.tostring(srdf, encoding="unicode")


def _table(config, sim_path):
    source = (sim_path.parent / config["urdf"]).resolve()
    tree = ET.parse(source).getroot()
    if tree.findall("joint") or len(tree.findall("link")) != 1:
        raise ValueError(
            "Table must be a single rigid link; articulated tables are unsupported"
        )
    primitives = []
    for collision in tree.findall("link/collision"):
        origin = collision.find("origin")
        if origin is None:
            origin = ET.Element("origin")
        geometry = collision.find("geometry")
        if len(geometry) != 1:
            raise ValueError("Table collision must contain one primitive")
        shape = geometry[0]
        if shape.tag == "box":
            dimensions = _xyz(shape, "size").tolist()
        elif shape.tag == "cylinder":
            dimensions = [float(shape.get("length")), float(shape.get("radius"))]
        else:
            raise ValueError(f"Unsupported table collision geometry: {shape.tag}")
        if not all(math.isfinite(v) and v > 0 for v in dimensions):
            raise ValueError("Table dimensions must be finite and positive")
        primitives.append(
            {
                "type": shape.tag,
                "dimensions": dimensions,
                "position": (
                    _xyz(origin, "xyz") + np.array(config["position"])
                ).tolist(),
                "orientation_xyzw": Rotation.from_euler("xyz", _xyz(origin, "rpy"))
                .as_quat()
                .tolist(),
            }
        )
    if not primitives:
        raise ValueError("Table has no collision geometry")
    return {"id": "isaac_workcell_table", "frame_id": "world", "primitives": primitives}


def load_configuration(sim_path=None, scene_path=None):
    sim_path = (
        Path(sim_path)
        if sim_path
        else Path(get_package_share_directory("lia_moveit_isaac"))
        / "lia_sim/conf/franka_lsharpa_rg20.json"
    )
    sim_path = sim_path.resolve()
    sim = json.loads(sim_path.read_text())
    if sim["schema_version"] != 1:
        raise ValueError("Unsupported Isaac configuration schema")
    source = (sim_path.parent / sim["robot_urdf"]).resolve()
    joint_names = [row["name"] for row in sim["joints"]]
    if len(joint_names) != 52 or len(set(joint_names)) != 52:
        raise ValueError("Isaac configuration must declare 52 unique driven joints")
    moveit_path = Path(get_package_share_directory("lia_moveit")) / "config"
    model = ET.parse(source).getroot()
    # The canonical fixed joint already has yaw=pi. Rename without another rotation.
    for element in model.iter():
        for key, value in list(element.attrib.items()):
            element.set(key, value.replace("lychee_root", "lia_root"))
    for mesh in model.findall(".//mesh"):
        relative = mesh.get("filename")
        path = (source.parent / relative).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing planning mesh: {path}")
        mesh.set("filename", path.as_uri())
    movable = [j for j in model.findall("joint") if j.get("type") != "fixed"]
    if (
        {j.get("name") for j in movable if j.find("mimic") is None} != set(joint_names)
        or len(movable) != 57
        or sum(j.find("mimic") is not None for j in movable) != 5
    ):
        raise ValueError(
            "Planning model must contain all 52 driven and five mimic joints"
        )
    description = ET.tostring(model, encoding="unicode")
    semantic = _semantic(model)

    def config(name):
        path = moveit_path / name
        return yaml.safe_load(path.read_text())

    planning = config("lia_fr3v2_joint_limits.yaml")
    planning.update(config("pilz_cartesian_limits.yaml"))
    params = {
        "use_sim_time": True,
        "robot_description": description,
        "robot_description_semantic": semantic,
        "robot_description_kinematics": config("kinematics.yaml"),
        "robot_description_planning": planning,
        "planning_pipelines": ["ompl", "pilz_industrial_motion_planner"],
        "default_planning_pipeline": "ompl",
        "ompl": config("ompl_planning.yaml"),
        "pilz_industrial_motion_planner": config("pilz_planning.yaml"),
        "allow_trajectory_execution": False,
        "moveit_manage_controllers": False,
        "disable_capabilities": "move_group/MoveGroupExecuteTrajectoryAction",
        "publish_planning_scene": True,
        "publish_geometry_updates": True,
        "publish_state_updates": True,
        "publish_transforms_updates": True,
        "publish_robot_description": True,
        "publish_robot_description_semantic": True,
    }
    calibration_path = (sim_path.parent / sim["camera"]["extrinsics"]).resolve()
    calibration = json.loads(calibration_path.read_text())
    ext = calibration["camera_to_base"]
    gravity = np.array(calibration["gravity_down_camera"], dtype=float)
    up = -gravity / np.linalg.norm(gravity)
    forward = np.array([0.0, 0.0, 1.0])
    x = forward - up * np.dot(forward, up)
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    tabletop_rotation = (
        Rotation.from_matrix(np.column_stack((x, y, up))).as_quat().tolist()
    )
    transforms = [
        {
            "parent": "world",
            "child": "lia_root",
            "xyz": [0.0, 0.0, 0.0],
            "xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        {
            "parent": ext["parent_frame"],
            "child": ext["source_frame"],
            "xyz": ext["translation"],
            "xyzw": Rotation.from_quat(ext["quaternion_xyzw"]).as_quat().tolist(),
        },
        {
            "parent": ext["source_frame"],
            "child": calibration["frames"]["tabletop_frame"]["default_name"],
            "xyz": [0.0, 0.0, 0.0],
            "xyzw": tabletop_rotation,
        },
    ]
    # This compatibility deployment owns a selected external scene. Robot
    # assembly configuration no longer embeds environment/table geometry.
    if scene_path is None:
        scene_path = sim_path.parent / "scenes/lemon_tabletop.yaml"
    scene_data = yaml.safe_load(Path(scene_path).read_text())
    table_entities = [
        entity for entity in scene_data["entities"] if entity["name"] == "table"
    ]
    if len(table_entities) != 1 or table_entities[0]["kind"] != "urdf":
        raise ValueError(
            "Compatibility MoveIt deployment requires one explicit URDF table"
        )
    entity = table_entities[0]
    asset = entity["asset"]
    prefix = "package://lia_sim/"
    source = (
        (sim_path.parent.parent / asset[len(prefix) :])
        if asset.startswith(prefix)
        else Path(scene_path).parent / asset
    )
    table = _table(
        {"urdf": str(source.resolve()), "position": entity["position"]}, sim_path
    )
    metadata = {
        "schema_version": 1,
        "robot_name": model.get("name"),
        "root_frame": "lia_root",
        "independent_dof": 52,
        "mimic_joints": 5,
        "joint_names": joint_names,
        "static_transforms": transforms,
        "table": table,
        "execution_enabled": False,
        "use_sim_time": True,
        "coverage": {
            "robot": "Canonical dual FR3, left Sharpa and right L20-as-G20 collision geometry",
            "self_collision": "Existing arm SRDF exclusions plus rigid-body and joint adjacency; not sampled validation",
            "world": "All collision primitives from the Isaac table asset at its configured world position",
            "excluded": [
                "lemon",
                "knife",
                "attached objects",
                "contact/grasp validity",
            ],
            "camera": "Calibrated camera alias and gravity tabletop; Isaac owns world -> cam0_color_optical_frame",
            "readiness": "Service/model/table/current-state presence; sensor freshness and physical validity belong to runner checks",
        },
        "ready": False,
    }
    return params, metadata

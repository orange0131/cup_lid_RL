"""Load the assembly model and validate its joints, limits and resources."""

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def load_model(config_path, *, independent_count, mimic_count=0):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    asset = (config_path.parent / config["robot_urdf"]).resolve()
    model = ET.parse(asset).getroot()
    for filename in {mesh.get("filename") for mesh in model.findall(".//mesh")}:
        path = asset.parent / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing robot mesh: {path}")
    joints = model.findall("joint")
    driven = {
        joint.get("name"): joint
        for joint in joints
        if joint.get("type") == "revolute" and joint.find("mimic") is None
    }
    mimics = [joint.get("name") for joint in joints if joint.find("mimic") is not None]
    names = [item["name"] for item in config["joints"]]
    if (
        len(names) != independent_count
        or len(set(names)) != independent_count
        or set(names) != set(driven)
        or len(mimics) != mimic_count
    ):
        raise ValueError(
            f"Model must match {independent_count} independent + {mimic_count} mimic joints"
        )
    for item in config["joints"]:
        limit = driven[item["name"]].find("limit")
        if (item["lower"], item["upper"]) != (
            float(limit.get("lower")),
            float(limit.get("upper")),
        ):
            raise ValueError(f"Model/URDF limits disagree: {item['name']}")
        if not item["lower"] <= item["initial"] <= item["upper"]:
            raise ValueError(f"Initial joint target exceeds limits: {item['name']}")
        if any(
            not math.isfinite(item[key]) or item[key] < 0
            for key in ("kp", "kd", "effort_limit")
        ):
            raise ValueError(f"Invalid drive gain: {item['name']}")
    groups = [name for group in config["groups"].values() for name in group]
    if len(groups) != len(set(groups)) or set(groups) != set(names):
        raise ValueError("Model groups must partition independent joints")
    config.update(
        robot_path=str(asset), config_path=str(config_path.resolve()), mimics=mimics
    )
    return config

"""Installation calibration: measured transforms written into an assembly's URDF."""

from __future__ import annotations

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

import yaml
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Mount:
    """The measured pose of link `child` in link `parent`."""

    parent: str
    child: str
    translation_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]

    def __post_init__(self):
        values = (*self.translation_m, *self.quaternion_xyzw)
        if len(values) != 7 or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in values
        ):
            raise ValueError(
                f"mount {self.parent}->{self.child} needs a finite translation and quaternion"
            )


def load_mounts(path: str, *, robot_type: str, robot_id: str) -> tuple[Mount, ...]:
    with open(path) as file:
        data = yaml.safe_load(file)
    if data.get("robot_type") != robot_type or data.get("robot_id") != robot_id:
        raise ValueError(
            f"{path} calibrates {data.get('robot_type')}/{data.get('robot_id')}, "
            f"not {robot_type}/{robot_id}"
        )
    return tuple(
        Mount(
            item["parent_frame"],
            item["child_frame"],
            tuple(item["translation_m"]),
            tuple(item["quaternion_xyzw"]),
        )
        for item in data.get("transforms", ())
    )


def mount(urdf: str, mounts: tuple[Mount, ...]) -> str:
    """Set each mount on the fixed joint between its links, or attach its child as a new leaf link."""
    if not mounts:
        return urdf
    robot = ET.fromstring(urdf)
    links = {link.get("name") for link in robot.iter("link")}
    for item in mounts:
        if item.parent not in links:
            raise ValueError(f"mount parent {item.parent} is not a URDF link")
        joint = next(
            (
                joint
                for joint in robot.iter("joint")
                if joint.find("parent").get("link") == item.parent
                and joint.find("child").get("link") == item.child
            ),
            None,
        )
        if joint is None:
            if item.child in links:
                raise ValueError(
                    f"{item.child} already hangs from another link than {item.parent}"
                )
            ET.SubElement(robot, "link", name=item.child)
            joint = ET.SubElement(
                robot, "joint", name=f"{item.parent}_to_{item.child}", type="fixed"
            )
            ET.SubElement(joint, "parent", link=item.parent)
            ET.SubElement(joint, "child", link=item.child)
            links.add(item.child)
        elif joint.get("type") != "fixed":
            raise ValueError(
                f"{item.parent}->{item.child} moves, so it cannot be calibrated"
            )
        origin = joint.find("origin")
        if origin is None:
            origin = ET.SubElement(joint, "origin")
        rpy = Rotation.from_quat(item.quaternion_xyzw).as_euler("xyz")
        origin.set("xyz", " ".join(repr(float(v)) for v in item.translation_m))
        origin.set("rpy", " ".join(repr(float(v)) for v in rpy))
    return ET.tostring(robot, encoding="unicode")

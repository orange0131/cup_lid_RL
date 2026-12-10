"""Rebuild the two fixed hand variants from checked-in assembly and vendor models.

Run from any directory with Python 3. Meshes for the existing base, arms and
left Sharpa are shared by relative paths within the installed lia-sim package.
"""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "lia-sim/src/lia_sim"
ASSETS = PACKAGE / "assets/robots"
ORIGINAL = ASSETS / "lychee_dual_fr3_lsharpa_rg20"


def descendants(model, root):
    links = {root}
    while True:
        children = {
            joint.find("child").get("link")
            for joint in model.findall("joint")
            if joint.find("parent").get("link") in links
        }
        if children <= links:
            return links
        links.update(children)


def fixed_joint(name, parent, child, xyz, rpy):
    joint = ET.Element("joint", name=name, type="fixed")
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    ET.SubElement(joint, "origin", xyz=xyz, rpy=rpy)
    return joint


def assemble(hand):
    name = "franka_" + hand
    destination = ASSETS / name
    destination.mkdir(parents=True, exist_ok=True)
    original = ET.parse(ORIGINAL / "lychee_dual_fr3_lsharpa_rg20.urdf").getroot()
    model = deepcopy(original)
    model.set("name", name)
    hand_links = descendants(original, "left_hand_flange") | descendants(
        original, "right_g20_base_link"
    )
    for element in list(model):
        if (element.tag == "link" and element.get("name") in hand_links) or (
            element.tag == "joint" and element.find("child").get("link") in hand_links
        ):
            model.remove(element)
    for mesh in model.findall(".//mesh"):
        mesh.set("filename", "../" + ORIGINAL.name + "/" + mesh.get("filename"))

    config = json.loads((PACKAGE / "conf/franka_lsharpa_rg20.json").read_text())
    config["robot_urdf"] = f"../assets/robots/{name}/{name}.urdf"
    config["joints"] = [
        item for item in config["joints"] if "_fr3v2_joint" in item["name"]
    ]
    config["groups"] = {
        group: names
        for group, names in config["groups"].items()
        if group.endswith("arm")
    }
    config["hand_types"] = {"left_hand": hand, "right_hand": hand}
    config["hand_roots"] = {}
    config["provenance"] = {
        "assembly": f"lia_robot_description/robots/lia_dual_fr3_{hand}",
        "base_and_arms": "Unchanged from packaged lychee_dual_fr3_lsharpa_rg20",
        "camera": "Shared cam0 calibration and uncalibrated wrist camera placeholders",
        "hand_drives": "Sharpa: existing LitChiMimic gains; Wuji: simulation tuning with official URDF Nm effort caps",
    }
    left_gains = {
        item["name"].removeprefix("left_"): item
        for item in json.loads((PACKAGE / "conf/franka_lsharpa_rg20.json").read_text())[
            "joints"
        ]
        if item["name"].startswith("left_") and "_fr3v2_" not in item["name"]
    }
    vendor = ROOT / "ros2/src/vendor" / (hand + "_description")
    source_metadata = json.loads((vendor / "SOURCE.json").read_text())
    if hand == "wuji":
        assembly = ET.parse(
            ROOT
            / "ros2/src/lia_robot_description/robots/lia_dual_fr3_wuji/lia_dual_fr3_wuji.urdf.xacro"
        ).getroot()
    for side in ("left", "right"):
        source = vendor / source_metadata["urdf"][side]
        official = ET.parse(source).getroot()
        for element in official:
            if element.tag not in ("link", "joint"):
                continue
            element = deepcopy(element)
            for mesh in element.findall(".//mesh"):
                filename = Path(mesh.get("filename")).name
                if hand == "sharpa" and side == "left":
                    target = ORIGINAL / "meshes/left_sharpa_wave/meshes" / filename
                else:
                    target = destination / "meshes" / side / filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    mesh_source = (
                        source.parent / "meshes" / filename
                        if hand == "sharpa"
                        else source.parent.parent / "meshes" / side / filename
                    )
                    shutil.copyfile(mesh_source, target)
                mesh.set(
                    "filename",
                    str(target.relative_to(destination))
                    if target.is_relative_to(destination)
                    else f"../{ORIGINAL.name}/meshes/left_sharpa_wave/meshes/{filename}",
                )
            model.append(element)
        if hand == "sharpa":
            for suffix in ("flange", "wrist"):
                link = deepcopy(original.find(f"link[@name='left_hand_{suffix}']"))
                if side == "right":
                    link.set("name", "right_hand_" + suffix)
                for mesh in link.findall(".//mesh"):
                    mesh.set(
                        "filename", "../" + ORIGINAL.name + "/" + mesh.get("filename")
                    )
                model.append(link)
            rpy = (
                "0.0 0.0 3.141592653589793"
                if side == "left"
                else "0.0 0.0 4.71238898038469"
            )
            model.extend(
                [
                    fixed_joint(
                        f"{side}_fr3v2_link8_to_{side}_hand_flange",
                        f"{side}_fr3v2_link8",
                        f"{side}_hand_flange",
                        "0 0 0",
                        rpy,
                    ),
                    fixed_joint(
                        f"{side}_hand_flange_fix_joint",
                        f"{side}_hand_flange",
                        f"{side}_hand_wrist",
                        "0 0 0.0005",
                        "0 0 0",
                    ),
                    fixed_joint(
                        f"{side}_hand_wrist_fix_joint",
                        f"{side}_hand_wrist",
                        f"{side}_hand_C_MC",
                        "0 0 0.029",
                        "0 0 0",
                    ),
                ]
            )
            config["hand_roots"][side + "_hand"] = side + "_hand_flange"
        else:
            root = "l_wrist" if side == "left" else "r_wrist"
            model.append(
                deepcopy(assembly.find(f"joint[@name='{side}_fr3v2_link8_to_{root}']"))
            )
            config["hand_roots"][side + "_hand"] = root
            config["provenance"]["hand_mounts"] = (
                "reference_uncalibrated: lia_dual_fr3_wuji.urdf.xacro aligns wrist -Z with flange +Z using roll pi"
            )
        driven = [
            joint
            for joint in official.findall("joint")
            if joint.get("type") == "revolute"
        ]
        config["groups"][side + "_hand"] = [joint.get("name") for joint in driven]
        for joint in driven:
            limit = joint.find("limit")
            item = {
                "name": joint.get("name"),
                "lower": float(limit.get("lower")),
                "upper": float(limit.get("upper")),
                "initial": 0.0,
                "kp": 3.0,
                "kd": 0.05,
                "effort_limit": float(limit.get("effort")),
            }
            if hand == "sharpa":
                gains = left_gains[joint.get("name").removeprefix(side + "_")]
                item.update(kp=gains["kp"], kd=gains["kd"])
            config["joints"].append(item)
    ET.indent(model)
    ET.ElementTree(model).write(
        destination / (name + ".urdf"), encoding="utf-8", xml_declaration=True
    )
    (PACKAGE / "conf" / (name + ".json")).write_text(
        json.dumps(config, indent=2) + "\n"
    )
    for filename in ("LICENSE.txt", "NOTICE.txt") if hand == "sharpa" else ("LICENSE",):
        shutil.copyfile(vendor / filename, destination / filename)
    (destination / "provenance.json").write_text(
        json.dumps(
            {
                "assembly": name,
                "source": source_metadata,
                "shared_resources": "../lychee_dual_fr3_lsharpa_rg20",
                "mounts": config["provenance"].get(
                    "hand_mounts",
                    "Existing Lia Sharpa flange/wrist installation transforms",
                ),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"{name}: {len(config['joints'])} independent joints")


if __name__ == "__main__":
    for hand in ("sharpa", "wuji"):
        assemble(hand)

"""CPU check of the actual pinned USD limits against the official X5 URDF."""

import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from pxr import Usd, UsdPhysics

directory, output = Path(sys.argv[1]), Path(sys.argv[2])
stage = Usd.Stage.Open(str(directory / "ARX.usd"))
usd = {}
for prim in stage.Traverse():
    if prim.IsA(UsdPhysics.RevoluteJoint):
        joint = UsdPhysics.RevoluteJoint(prim)
        usd[prim.GetName()] = [
            math.radians(joint.GetLowerLimitAttr().Get()),
            math.radians(joint.GetUpperLimitAttr().Get()),
        ]
urdf = {}
for joint in ET.parse(directory / "X5A.urdf").getroot().findall("joint"):
    bound = joint.find("limit")
    if bound is not None and joint.attrib["name"] in usd:
        urdf[joint.attrib["name"]] = [
            float(bound.attrib["lower"]),
            float(bound.attrib["upper"]),
        ]
if len(urdf) != 6 or any(
    abs(u - v) > 1e-5 for name in urdf for u, v in zip(urdf[name], usd[name])
):
    raise SystemExit("official X5 USD and URDF joint bounds differ")
result = {
    "status": "passed",
    "unit": "rad",
    "usd_bounds": usd,
    "urdf_bounds": urdf,
    "asset_sha256": {
        n: hashlib.sha256((directory / n).read_bytes()).hexdigest()
        for n in ("ARX.usd", "X5A.urdf", "robot_config.yml")
    },
}
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))

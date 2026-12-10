"""Convert static LIBERO assets using Isaac's official file importer.

This tool never advances MuJoCo dynamics or renders in MuJoCo. Binary MSH
expansion preserves original geometry. Texture names are made unique because
the upstream converter otherwise overwrites different texture.png files.
"""

from pathlib import Path
import argparse
import hashlib
import shutil
import json
import xml.etree.ElementTree as ET
import struct
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--libero-assets", type=Path, required=True)
parser.add_argument("--robosuite-assets", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
source = args.source.resolve()
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
tree = ET.parse(source)
asset_receipts = []
for element in tree.getroot().iter():
    name = element.get("file")
    if not name:
        continue
    if "robosuite/models/assets/" in name:
        relative = name.split("robosuite/models/assets/", 1)[1]
        path = args.robosuite_assets / relative
    elif "/assets/" in name:
        relative = name.split("/assets/", 1)[1]
        path = args.libero_assets / relative
    else:
        raise ValueError(name)
    if not path.is_file():
        raise FileNotFoundError(path)
    original = path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    asset_receipts.append(
        {
            "xml_file": name,
            "relative": relative,
            "sha256": digest,
            "bytes": path.stat().st_size,
        }
    )
    if element.tag == "texture":
        unique = output / "texture-sources" / (digest[:16] + "-" + path.name)
        unique.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, unique)
        path = unique
    if path.suffix == ".msh":
        # The official importer accepts OBJ but not legacy LIBERO binary MSH.
        # Expand the exact source vertices, normals, UV and triangle indices.
        with path.open("rb") as stream:
            nv, nn, nt, nf = struct.unpack("<4i", stream.read(16))
            vertices = np.frombuffer(stream.read(nv * 12), dtype="<f4").reshape(nv, 3)
            normals = np.frombuffer(stream.read(nn * 12), dtype="<f4").reshape(nn, 3)
            uv = np.frombuffer(stream.read(nt * 8), dtype="<f4").reshape(nt, 2)
            faces = np.frombuffer(stream.read(nf * 12), dtype="<i4").reshape(nf, 3)
            assert not stream.read(1)
        assert nn in (0, nv) and nt in (0, nv)
        expanded = output / "expanded-meshes" / relative.replace(".msh", ".obj")
        expanded.parent.mkdir(parents=True, exist_ok=True)
        with expanded.open("w") as stream:
            for row in vertices:
                stream.write(
                    "v " + " ".join(format(float(v), ".9g") for v in row) + "\n"
                )
            for row in uv:
                stream.write(
                    "vt " + " ".join(format(float(v), ".9g") for v in row) + "\n"
                )
            for row in normals:
                stream.write(
                    "vn " + " ".join(format(float(v), ".9g") for v in row) + "\n"
                )
            for row in faces:
                labels = []
                for i in row + 1:
                    labels.append(
                        f"{i}/{i}/{i}" if nt and nn else f"{i}//{i}" if nn else str(i)
                    )
                stream.write("f " + " ".join(labels) + "\n")
        path = expanded
    element.set("file", str(path.resolve()))
localized = output / "localized.xml"
tree.write(localized, encoding="unicode")
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
exit_code = 0
try:
    from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig
    from pxr import Usd, UsdPhysics, UsdGeom

    path = MJCFImporter(
        MJCFImporterConfig(
            mjcf_path=str(localized),
            usd_path=str(output / "model"),
            import_scene=True,
            merge_mesh=False,
            fix_base=None,
        )
    ).import_mjcf()
    print("CONVERTED", path, flush=True)
    stage = Usd.Stage.Open(path)
    roots = [
        str(p.GetPath())
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    rigids = [
        str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    joints = [
        (str(p.GetPath()), str(p.GetTypeName()))
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.Joint)
    ]
    receipt = {
        "usd": path,
        "source_xml_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "importer": "Isaac Sim 6.1 MJCFImporter; static conversion only",
        "assets": asset_receipts,
        "default_prim": str(stage.GetDefaultPrim().GetPath()),
        "roots": roots,
        "rigids": rigids,
        "joints": joints,
        "cameras": [
            str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Camera)
        ],
    }
    (output / "conversion.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("ROOTS", roots, flush=True)
except Exception:
    import traceback

    traceback.print_exc()
    exit_code = 1
finally:
    app.close(exit_code=exit_code)

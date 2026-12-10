"""Restore source cube-file textures omitted by the official USD importer."""

import xml.etree.ElementTree as ET


def restore_texture_origin(stage, localized_xml):
    """Convert original file-texture top-left coordinates to USD bottom-left UV.

    Preserve mesh points, triangle topology, indexed UV layout and source files.
    Author UV values directly so the conversion also works in RTX material
    backends that ignore UsdTransform2d connected to a preview-surface sampler.
    """
    from pxr import Usd, UsdGeom

    xml = ET.parse(localized_xml)
    textures = {e.get("name"): e for e in xml.findall("./asset/texture")}
    materials = {e.get("name"): e for e in xml.findall("./asset/material")}
    geoms = {e.get("name"): e for e in xml.findall(".//geom")}
    receipts = []
    for prim in list(stage.Traverse()):
        geom = geoms.get(prim.GetName())
        if geom is None or geom.get("group") != "1":
            continue
        material = materials.get(geom.get("material"))
        texture = (
            textures.get(material.get("texture")) if material is not None else None
        )
        if texture is None or texture.get("type") != "2d" or not texture.get("file"):
            continue
        prim.SetInstanceable(False)
        for child in Usd.PrimRange(prim):
            if not child.IsA(UsdGeom.Mesh):
                continue
            uv = UsdGeom.PrimvarsAPI(child).GetPrimvar("st")
            if not uv:
                continue
            values = [(float(u), 1 - float(v)) for u, v in uv.Get()]
            uv.Set(values)
            receipts.append(
                {
                    "geometry": str(child.GetPath()),
                    "conversion": "source file top-left -> USD UV bottom-left",
                }
            )
    return receipts


def restore_cube_textures(stage, localized_xml):
    from pxr import UsdGeom, UsdShade, Sdf, Gf

    xml = ET.parse(localized_xml)
    textures = {e.get("name"): e for e in xml.findall("./asset/texture")}
    materials = {e.get("name"): e for e in xml.findall("./asset/material")}
    geoms = {e.get("name"): e for e in xml.findall(".//geom")}
    # Separate vertices per face preserve unit-cube shape and supply explicit
    # cube-face UV coordinates. Physics continues using the source collider.
    points = [
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
        (-1, 1, -1),
        (1, 1, -1),
        (1, -1, -1),
        (-1, -1, -1),
        (-1, -1, -1),
        (1, -1, -1),
        (1, -1, 1),
        (-1, -1, 1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, 1, 1),
        (1, 1, 1),
        (-1, 1, -1),
        (-1, -1, -1),
        (-1, -1, 1),
        (-1, 1, 1),
        (1, -1, -1),
        (1, 1, -1),
        (1, 1, 1),
        (1, -1, 1),
    ]
    receipts = []
    stage.GetPrimAtPath("/base/Materials").SetInstanceable(False)
    for prim in list(stage.Traverse()):
        geom = geoms.get(prim.GetName())
        if geom is None or not prim.IsA(UsdGeom.Cube) or geom.get("group") != "1":
            continue
        material = materials.get(geom.get("material"))
        texture = (
            textures.get(material.get("texture")) if material is not None else None
        )
        if texture is None or texture.get("type") != "cube" or not texture.get("file"):
            continue
        mesh = UsdGeom.Mesh.Define(stage, prim.GetPath())
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(list(range(24)))
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        ).Set([(0, 0), (1, 0), (1, 1), (0, 1)] * 6)
        binding = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        binding.GetPrim().SetInstanceable(False)
        sampler = UsdShade.Shader.Define(
            stage, binding.GetPath().AppendChild("LiaCubeTexture")
        )
        sampler.CreateIdAttr("UsdUVTexture")
        sampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(texture.get("file"))
        )
        sampler.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        sampler.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        sampler.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        uv = UsdShade.Shader.Define(stage, binding.GetPath().AppendChild("LiaCubeUV"))
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            uv.ConnectableAPI(), "result"
        )
        surface = UsdShade.Shader(
            stage.GetPrimAtPath(binding.GetPath().AppendChild("PreviewSurface"))
        )
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            sampler.ConnectableAPI(), "rgb"
        )
        receipts.append(
            {
                "geometry": str(prim.GetPath()),
                "texture": texture.get("file"),
                "conversion": "source cube visual to identical unit mesh with explicit face UV",
            }
        )
    return receipts

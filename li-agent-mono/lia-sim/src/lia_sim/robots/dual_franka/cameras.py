"""Connect one render product per camera to NVIDIA's ROS publishers."""

import json

import numpy as np
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from pxr import Gf, UsdGeom
from scipy.spatial.transform import Rotation

from pathlib import Path


def cameras(stage, config, output):
    calibration = json.loads(
        (
            Path(config["config_path"]).parent / config["camera"]["extrinsics"]
        ).read_text()
    )
    base = next(p for p in stage.Traverse() if p.GetName() == "left_fr3v2_link0")
    world_base = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(base)).T
    ext = calibration["camera_to_base"]
    base_optical = np.eye(4)
    base_optical[:3, :3] = Rotation.from_quat(ext["quaternion_xyzw"]).as_matrix()
    base_optical[:3, 3] = ext["translation"]
    world_optical = world_base @ base_optical
    world_usd = world_optical @ np.diag([1, -1, -1, 1])
    specs = [("cam0", config["camera"], "/World/cam0", world_usd.T)]
    wrist_geometry = {}
    for spec in config["wrist_cameras"]:
        name = spec["name"]
        parent = next(p for p in stage.Traverse() if p.GetName() == spec["parent_link"])
        optical_path = str(parent.GetPath()) + "/" + name + "_color_optical_frame"
        local = np.eye(4)
        local[:3, :3] = Rotation.from_quat(spec["orientation_xyzw"]).as_matrix()
        local[:3, 3] = spec["position"]
        optical = UsdGeom.Xform.Define(stage, optical_path)
        optical.AddTransformOp().Set(Gf.Matrix4d(local.T.tolist()))
        # A child USD camera converts the optical axes without changing the TF frame.
        path = optical_path + "/" + name
        specs.append((name, spec, path, np.diag([1, -1, -1, 1])))
        wrist_geometry[name] = {
            "parent_link": spec["parent_link"],
            "parent_prim": str(parent.GetPath()),
            "optical_prim": optical_path,
            "camera_prim": path,
            "parent_optical": local.tolist(),
            "calibration_status": spec["calibration_status"],
        }
    result = {}
    for name, spec, path, matrix in specs:
        camera = UsdGeom.Camera.Define(stage, path)
        camera.AddTransformOp().Set(Gf.Matrix4d(matrix.tolist()))
        camera.CreateFocalLengthAttr(spec["focal_length_mm"])
        camera.CreateClippingRangeAttr(Gf.Vec2f(*spec["clipping_range_m"]))
        sensor = CameraSensor(
            RtxCamera(
                path, tick_rate=config["camera_hz"], reset_xform_op_properties=False
            ),
            resolution=(spec["height"], spec["width"]),
            annotators=["rgb", "distance_to_image_plane", "instance_segmentation"],
        )
        result[name] = {
            "sensor": sensor,
            "camera_prim": path,
            "frame_id": name + "_color_optical_frame",
            "optical_prim": path.rsplit("/", 1)[0] if name in wrist_geometry else "",
            "parent_frame": spec.get("parent_link", "world"),
        }
    (output / "camera-geometry.json").write_text(
        json.dumps(
            {
                "world_optical": world_optical.tolist(),
                "base_optical": base_optical.tolist(),
                "world_base": world_base.tolist(),
                "wrist_cameras": wrist_geometry,
            },
            indent=2,
        )
    )
    return result

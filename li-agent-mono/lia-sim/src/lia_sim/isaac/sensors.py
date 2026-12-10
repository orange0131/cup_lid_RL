"""Create world cameras and ROS graphs without a specific robot contract."""

import numpy as np
from pxr import Gf, UsdGeom
from scipy.spatial.transform import Rotation


def world_cameras(stage, scene, runtime):
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

    result = {}
    for spec in scene.cameras:
        path = "/World/Sensors/" + spec.name
        prim = UsdGeom.Camera.Define(stage, path)
        view = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*spec.position), Gf.Vec3d(*spec.target), Gf.Vec3d(0, 0, 1)
        )
        prim.AddTransformOp().Set(view.GetInverse())
        prim.CreateFocalLengthAttr(spec.focal_length_mm)
        prim.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        result[spec.name] = {
            "sensor": CameraSensor(
                RtxCamera(
                    path, tick_rate=runtime.camera_hz, reset_xform_op_properties=False
                ),
                resolution=(spec.height, spec.width),
                annotators=["rgb"],
            ),
            "camera_prim": path,
            "frame_id": spec.name + "_color_optical_frame",
            "optical_prim": "",
            "parent_frame": "world",
            "rgb_only": True,
        }
    return result


def graph(stage, sensors, controls):
    import omni.graph.core as og

    keys = og.Controller.Keys
    nodes = [
        ("tick", "omni.graph.action.OnPlaybackTick"),
        ("time", "isaacsim.core.nodes.IsaacReadSimulationTime"),
        ("clock", "isaacsim.ros2.bridge.ROS2PublishClock"),
    ]
    connections = [
        ("tick.outputs:tick", "clock.inputs:execIn"),
        ("time.outputs:simulationTime", "clock.inputs:timeStamp"),
    ]
    values = [("time.inputs:resetOnStop", True)]
    for index, control in enumerate(controls):
        name = f"control_{index}"
        nodes.append((name, "isaacsim.ros2.control.ROS2ControlManager"))
        connections.append(("tick.outputs:tick", name + ".inputs:execIn"))
        values.extend(
            [
                (name + ".inputs:targetPrim", [control["prim_path"]]),
                (name + ".inputs:controllerConfig", control["controller_path"]),
                (name + ".inputs:namespace", control["namespace"]),
            ]
        )
    for name, stream in sensors.items():
        render_product = str(stream["sensor"].render_product.GetPath())
        kinds = [("rgb", "rgb"), ("info", "info")]
        if not stream.get("rgb_only"):
            kinds.extend([("depth", "depth"), ("gt", "instance_segmentation")])
        for suffix, kind in kinds:
            node = f"{name}_{suffix}"
            node_type = "ROS2CameraInfoHelper" if kind == "info" else "ROS2CameraHelper"
            nodes.append((node, "isaacsim.ros2.bridge." + node_type))
            connections.append(("tick.outputs:tick", node + ".inputs:execIn"))
            topic = {
                "rgb": "color/image_raw",
                "depth": "depth/image_raw",
                "gt": "instance_segmentation",
                "info": "camera_info",
            }[suffix]
            values.extend(
                [
                    (node + ".inputs:renderProductPath", render_product),
                    (node + ".inputs:frameId", stream["frame_id"]),
                    (node + ".inputs:topicName", "/" + name + "/" + topic),
                ]
            )
            if kind != "info":
                values.append((node + ".inputs:type", kind))
            if suffix == "gt":
                values.extend(
                    [
                        (node + ".inputs:enableSemanticLabels", True),
                        (
                            node + ".inputs:semanticLabelsTopicName",
                            "/" + name + "/instance_labels",
                        ),
                    ]
                )
        optical_path = stream["optical_prim"]
        if optical_path:
            optical = np.array(
                UsdGeom.Xformable(
                    stage.GetPrimAtPath(optical_path)
                ).GetLocalTransformation()
            ).T
        else:
            camera = stage.GetPrimAtPath(stream["camera_prim"])
            optical = np.array(
                UsdGeom.XformCache().GetLocalToWorldTransform(camera)
            ).T @ np.diag([1, -1, -1, 1])
        tf = name + "_tf"
        nodes.append((tf, "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"))
        connections.extend(
            [
                ("tick.outputs:tick", tf + ".inputs:execIn"),
                ("time.outputs:simulationTime", tf + ".inputs:timeStamp"),
            ]
        )
        values.extend(
            [
                (tf + ".inputs:topicName", "/tf_static"),
                (tf + ".inputs:staticPublisher", True),
                (tf + ".inputs:parentFrameId", stream["parent_frame"]),
                (tf + ".inputs:childFrameId", stream["frame_id"]),
                (tf + ".inputs:translation", optical[:3, 3].tolist()),
                (
                    tf + ".inputs:rotation",
                    Rotation.from_matrix(optical[:3, :3]).as_quat().tolist(),
                ),
            ]
        )
    og.Controller.edit(
        {"graph_path": "/World/ROS", "evaluator_name": "execution"},
        {keys.CREATE_NODES: nodes, keys.CONNECT: connections, keys.SET_VALUES: values},
    )

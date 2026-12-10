"""Initialize only the configured workcell table through the official PlanningScene API."""

import numpy as np
from scipy.spatial.transform import Rotation


def table_scene(table):
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import CollisionObject, PlanningScene
    from shape_msgs.msg import SolidPrimitive

    scene = PlanningScene(is_diff=True)
    scene.robot_state.is_diff = True
    obj = CollisionObject(id=table["id"], operation=CollisionObject.ADD)
    obj.header.frame_id = table["frame_id"]
    obj.pose.orientation.w = 1.0
    for spec in table["primitives"]:
        obj.primitives.append(
            SolidPrimitive(
                type=SolidPrimitive.BOX
                if spec["type"] == "box"
                else SolidPrimitive.CYLINDER,
                dimensions=spec["dimensions"],
            )
        )
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, spec["position"])
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = map(float, spec["orientation_xyzw"])
        obj.primitive_poses.append(pose)
    scene.world.collision_objects.append(obj)
    return scene


def same_table(actual, expected):
    # MoveIt may re-express the object around its first shape and serialize it
    # in the model frame. world -> lia_root is explicitly identity in this deployment.
    if actual.header.frame_id not in {"world", "lia_root"}:
        return False
    if len(actual.primitives) != len(expected.primitives):
        return False
    if len(actual.primitive_poses) != len(actual.primitives):
        return False

    def transform(pose):
        q = pose.orientation
        result = np.eye(4)
        result[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        result[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
        return result

    try:
        left, right = transform(actual.pose), transform(expected.pose)
        return all(
            a.type == b.type
            and len(a.dimensions) == len(b.dimensions)
            and np.allclose(a.dimensions, b.dimensions, rtol=0, atol=1e-9)
            and np.allclose(
                left @ transform(ap), right @ transform(bp), rtol=0, atol=1e-9
            )
            for a, b, ap, bp in zip(
                actual.primitives,
                expected.primitives,
                actual.primitive_poses,
                expected.primitive_poses,
                strict=True,
            )
        )
    except ValueError:
        return False


def initialize(client, table):
    from moveit_msgs.srv import ApplyPlanningScene
    from .readiness import get_scene, table_present

    applied = client.call(
        ApplyPlanningScene,
        "apply_planning_scene",
        ApplyPlanningScene.Request(scene=table_scene(table)),
    )
    if not applied.success:
        raise RuntimeError("MoveIt rejected the configured table planning scene")
    while not table_present(get_scene(client), table):
        client.pause()


def main(argv=None):
    import argparse
    from rclpy.utilities import remove_ros_args
    from .configuration import load_configuration
    from .ros import RosClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(remove_ros_args()[1:] if argv is None else argv)
    _, metadata = load_configuration()
    with RosClient("isaac_planning_scene", args.timeout) as client:
        initialize(client, metadata["table"])
    print("Isaac workcell table initialized and verified")
    return 0

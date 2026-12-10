"""Read back planning readiness without executing goals or mutating the deployment."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET
import math

from ament_index_python.packages import get_package_share_directory
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import (
    GetMotionPlan,
    GetPlanningScene,
    GetPositionIK,
    GetStateValidity,
)
from rcl_interfaces.srv import GetParameters

from .configuration import load_configuration
from .ros import RosClient
from .scene import same_table, table_scene


def _xml_signature(xml):
    def signature(element):
        attrs = dict(element.attrib)
        if element.tag == "mesh":
            uri = urlparse(attrs["filename"])
            if uri.scheme == "file":
                if uri.netloc:
                    raise ValueError("Only local file mesh URIs are supported")
                path = Path(unquote(uri.path))
            elif uri.scheme == "package":
                path = Path(get_package_share_directory(uri.netloc)) / unquote(
                    uri.path
                ).lstrip("/")
            else:
                raise ValueError("Planning mesh must have a resolved file/package URI")
            if not path.is_file():
                raise FileNotFoundError(f"Missing planning mesh: {path}")
            attrs["filename"] = path.resolve().as_uri()
        return (
            element.tag,
            tuple(sorted(attrs.items())),
            (element.text or "").strip(),
            tuple(sorted(signature(child) for child in element)),
        )

    return signature(ET.fromstring(xml))


def validate_parameters(values, params):
    if (
        len(values) != 5
        or values[0].type != 4
        or values[3].type != 4
        or values[1].type != 1
        or values[1].bool_value
        or values[2].type != 1
        or not values[2].bool_value
        or values[4].type != 1
        or values[4].bool_value
    ):
        raise RuntimeError(
            "MoveIt disabled execution/controller management or simulated clock does not match deployment"
        )
    try:
        for index, name in (
            (0, "robot_description"),
            (3, "robot_description_semantic"),
        ):
            if _xml_signature(values[index].string_value) != _xml_signature(
                params[name]
            ):
                raise ValueError(name)
    except (ValueError, KeyError, OSError, ET.ParseError) as error:
        raise RuntimeError(
            "MoveIt model/semantics do not match the configured workcell"
        ) from error


def get_scene(client):
    return client.call(
        GetPlanningScene,
        "get_planning_scene",
        GetPlanningScene.Request(
            components=PlanningSceneComponents(
                components=(
                    PlanningSceneComponents.ROBOT_STATE
                    | PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
                )
            )
        ),
    ).scene


def table_present(scene, table):
    actual = next(
        (obj for obj in scene.world.collision_objects if obj.id == table["id"]), None
    )
    if actual is None:
        return False
    if not same_table(actual, table_scene(table).world.collision_objects[0]):
        raise RuntimeError(
            "Planning scene table geometry does not match the Isaac asset"
        )
    return True


def verify(client, params, metadata):
    client.wait_action(MoveGroup, "move_action")
    for kind, name in (
        (GetMotionPlan, "plan_kinematic_path"),
        (GetPositionIK, "compute_ik"),
        (GetStateValidity, "check_state_validity"),
    ):
        client.wait_service(kind, name)
    values = client.call(
        GetParameters,
        "move_group/get_parameters",
        GetParameters.Request(
            names=[
                "robot_description",
                "allow_trajectory_execution",
                "use_sim_time",
                "robot_description_semantic",
                "moveit_manage_controllers",
            ]
        ),
    ).values
    validate_parameters(values, params)
    while True:
        scene = get_scene(client)
        state = scene.robot_state.joint_state
        if (
            table_present(scene, metadata["table"])
            and set(metadata["joint_names"]) <= set(state.name)
            and len(state.name) == len(state.position)
            and len(set(state.name)) == len(state.name)
            and all(math.isfinite(v) for v in state.position)
        ):
            break
        client.pause()
    stamp = state.header.stamp.sec + state.header.stamp.nanosec / 1e9
    result = deepcopy(metadata)
    result["ready"] = True
    result["readiness"] = {
        "joint_state_stamp": stamp if stamp > 0 else None,
        "joint_count": len(state.name),
        "state_source": "MoveIt planning scene snapshot; measured freshness not established",
        "table_readback": True,
        "model_readback": True,
        "semantics_readback": True,
    }
    return result


def main(argv=None):
    from rclpy.utilities import remove_ros_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(remove_ros_args()[1:] if argv is None else argv)
    params, metadata = load_configuration()
    with RosClient("isaac_planning_readiness", args.timeout) as client:
        result = verify(client, params, metadata)
    print("READINESS_JSON=" + json.dumps(result))
    return 0

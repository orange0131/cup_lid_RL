"""Verify scene writes are deployment-owned and readiness is strictly read-only."""

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import CollisionObject
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rcl_interfaces.msg import ParameterValue
from rcl_interfaces.srv import GetParameters
import pytest

from lia_moveit_isaac.configuration import load_configuration
from lia_moveit_isaac.readiness import validate_parameters, verify
from lia_moveit_isaac.scene import initialize, table_scene


@pytest.fixture
def configuration():
    return load_configuration()


def values(params):
    return [
        ParameterValue(type=4, string_value=params["robot_description"]),
        ParameterValue(type=1, bool_value=False),
        ParameterValue(type=1, bool_value=True),
        ParameterValue(type=4, string_value=params["robot_description_semantic"]),
        ParameterValue(type=1, bool_value=False),
    ]


class Client:
    def __init__(
        self,
        params,
        metadata,
        *,
        table=True,
        state=True,
        reject=False,
        wrong_table=False,
    ):
        self.calls = []
        self.values = values(params)
        self.reject = reject
        self.scene = table_scene(metadata["table"])
        self.scene.world.collision_objects.append(CollisionObject(id="unrelated"))
        if not table:
            self.scene.world.collision_objects.pop(0)
        if wrong_table:
            self.scene.world.collision_objects[0].primitives[0].dimensions[0] += 0.01
        if state:
            self.scene.robot_state.joint_state.name = list(metadata["joint_names"])
            self.scene.robot_state.joint_state.position = [0.0] * 52

    def wait_action(self, kind, name):
        assert kind is MoveGroup and name == "move_action"
        self.calls.append(("wait_action", name))

    def wait_service(self, kind, name):
        self.calls.append(("wait_service", name))

    def call(self, kind, name, request):
        self.calls.append((kind, name, request))
        if kind is GetParameters:
            return GetParameters.Response(values=self.values)
        if kind is GetPlanningScene:
            return GetPlanningScene.Response(scene=self.scene)
        if kind is ApplyPlanningScene:
            assert request.scene.is_diff and request.scene.robot_state.is_diff
            assert not request.scene.robot_state.joint_state.name
            assert not request.scene.robot_state.attached_collision_objects
            assert [obj.id for obj in request.scene.world.collision_objects] == [
                "isaac_workcell_table"
            ]
            if not self.reject:
                self.scene.world.collision_objects.insert(
                    0, request.scene.world.collision_objects[0]
                )
            return ApplyPlanningScene.Response(success=not self.reject)
        raise AssertionError(kind)

    def pause(self):
        raise TimeoutError("timed out")


def test_scene_initialize_preserves_unrelated_world_and_robot_state(configuration):
    params, metadata = configuration
    client = Client(params, metadata, table=False)
    state = deepcopy(client.scene.robot_state)
    initialize(client, metadata["table"])
    assert [obj.id for obj in client.scene.world.collision_objects] == [
        "isaac_workcell_table",
        "unrelated",
    ]
    assert client.scene.robot_state == state


def test_scene_initializer_rejects_service_failure(configuration):
    params, metadata = configuration
    with pytest.raises(RuntimeError, match="rejected"):
        initialize(Client(params, metadata, reject=True), metadata["table"])


def test_readiness_is_read_only_and_does_not_claim_measured_freshness(configuration):
    params, metadata = configuration
    client = Client(params, metadata)
    before = deepcopy(client.scene)
    result = verify(client, params, metadata)
    assert result["ready"] and result["readiness"]["joint_count"] == 52
    assert result["readiness"]["joint_state_stamp"] is None
    assert "measured freshness not established" in result["readiness"]["state_source"]
    assert client.scene == before
    assert not any(call[0] is ApplyPlanningScene for call in client.calls)
    assert metadata["ready"] is False


@pytest.mark.parametrize(
    "fault,match",
    [
        ({"table": False}, "timed out"),
        ({"state": False}, "timed out"),
        ({"wrong_table": True}, "table geometry"),
    ],
)
def test_invalid_scene_readiness_fails(configuration, fault, match):
    params, metadata = configuration
    with pytest.raises((RuntimeError, TimeoutError), match=match):
        verify(Client(params, metadata, **fault), params, metadata)


@pytest.mark.parametrize("change", ["duplicate", "missing_position", "nan"])
def test_invalid_named_state(configuration, change):
    params, metadata = configuration
    client = Client(params, metadata)
    state = client.scene.robot_state.joint_state
    if change == "duplicate":
        state.name[-1] = state.name[0]
    elif change == "missing_position":
        state.position.pop()
    else:
        state.position[0] = float("nan")
    with pytest.raises(TimeoutError):
        verify(client, params, metadata)


@pytest.mark.parametrize(
    "index,changed",
    [
        (0, ParameterValue(type=4, string_value="<robot/>")),
        (1, ParameterValue(type=1, bool_value=True)),
        (2, ParameterValue(type=1, bool_value=False)),
        (3, ParameterValue(type=4, string_value="<robot/>")),
        (4, ParameterValue(type=1, bool_value=True)),
    ],
)
def test_wrong_model_semantics_clock_or_execution(configuration, index, changed):
    params, _ = configuration
    actual = values(params)
    actual[index] = changed
    with pytest.raises(RuntimeError):
        validate_parameters(actual, params)


def test_mesh_uri_and_xml_format_are_equivalent(configuration, tmp_path):
    params, _ = configuration
    actual = values(params)
    model = ET.fromstring(actual[0].string_value)
    first = model.find(".//mesh")
    source = Path(first.get("filename").removeprefix("file://"))
    target = tmp_path / "mesh alias.STL"
    target.symlink_to(source)
    first.set("filename", target.as_uri())
    ET.indent(model)
    actual[0].string_value = ET.tostring(model, encoding="unicode")
    validate_parameters(actual, params)
    target.unlink()
    target.write_bytes(b"wrong mesh")
    with pytest.raises(RuntimeError, match="model/semantics"):
        validate_parameters(actual, params)

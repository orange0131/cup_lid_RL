from dataclasses import replace
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from lia_robots.core.embodiment import Model
from lia_robots.robots.model_resources import bundle_resources
from lia_robots.rpc.codec import pack, unpack


def test_model_resources_survive_source_removal_and_rpc(tmp_path):
    source = tmp_path / "urdf"
    source.mkdir()
    mesh = tmp_path / "wrist.stl"
    mesh.write_bytes(b"mesh data")
    urdf = '<robot name="test"><link name="base"><visual><geometry><mesh filename="../wrist.stl"/></geometry></visual><collision><geometry><mesh filename="../wrist.stl"/></geometry></collision></link></robot>'
    model = Model(urdf, (), resources=bundle_resources(urdf, source))
    mesh.unlink()
    remote = unpack(pack(model))
    assert remote.resources == model.resources
    assert remote.urdf == urdf
    assert remote.digest == replace(model, resources=b"").digest
    with ZipFile(BytesIO(remote.resources)) as archive:
        assert archive.namelist() == ["../wrist.stl"]
        assert archive.read("../wrist.stl") == b"mesh data"


def test_missing_resource_is_reported_at_assembly(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.stl"):
        bundle_resources('<robot><mesh filename="missing.stl"/></robot>', tmp_path)
    assert bundle_resources('<robot name="empty"/>', tmp_path) == b""


@pytest.mark.parametrize("transport", ["unix", "ws"])
def test_remote_description_includes_resources(tmp_path, transport):
    from lia_robots.daemon import EmbodimentServer
    from lia_robots.robots.mock import MockEmbodiment
    from lia_robots.robots.remote import connect

    mesh = tmp_path / "wrist.stl"
    mesh.write_bytes(b"remote mesh")
    body = MockEmbodiment()
    urdf = body.model.urdf.replace(
        '<link name="base"/>',
        '<link name="base"><visual><geometry><mesh filename="wrist.stl"/></geometry></visual></link>',
    )
    body.model = replace(
        body.model, urdf=urdf, resources=bundle_resources(urdf, tmp_path)
    )
    mesh.unlink()
    endpoint = (
        f"unix://{tmp_path}/body.sock" if transport == "unix" else "ws://127.0.0.1:0"
    )
    with EmbodimentServer(body, robot_id="resources", endpoint=endpoint) as server:
        with connect(server.endpoint, robot_id="resources") as remote:
            assert remote.model.resources
            assert remote.model.resources == body.model.resources
            with ZipFile(BytesIO(remote.model.resources)) as archive:
                assert archive.read("wrist.stl") == b"remote mesh"


@pytest.mark.parametrize(
    "name", ["franka_wuji", "franka_sharpa", "franka_lsharpa_rg20"]
)
def test_shipped_model_resources_are_complete(name):
    from importlib import import_module
    from importlib.resources import files
    from xml.etree import ElementTree

    path = Path(str(files("lia_robots") / "resources/models" / name / "robot.urdf"))
    urdf = path.read_text()
    references = {
        node.attrib["filename"] for node in ElementTree.fromstring(urdf).iter("mesh")
    }
    instance = (
        Path(__file__).resolve().parents[2] / "data/robots" / f"{name}.isaac.yaml"
    )
    body = getattr(import_module(f"lia_robots.robots.{name}"), name)(instance)
    remote = unpack(pack(body.model))
    assert remote.urdf == urdf
    with ZipFile(BytesIO(remote.resources)) as archive:
        assert set(archive.namelist()) == references
        assert all(
            archive.read(name) == (path.parent / name).read_bytes()
            for name in references
        )

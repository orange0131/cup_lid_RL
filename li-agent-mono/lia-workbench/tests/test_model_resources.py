import hashlib
from io import BytesIO
from zipfile import ZipFile

import pytest

from lia_workbench.integrations.model import stage_model, materialize_model
from lia_workbench.record import Record
from lia_workbench.record._snapshot import prepare


def resource_model(reference="../meshes/wrist.stl", *, large=False):
    mesh = b"solid triangle\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid triangle\n"
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(reference, mesh)
        if large:
            archive.writestr("unused", b"x" * (9 * 1024**2))
    return {
        "urdf": f'<robot name="test"><link name="base"><visual><geometry><mesh filename="{reference}"/></geometry></visual></link></robot>',
        "resources": data.getvalue(),
        "chains": [],
        "coordinates": [],
    }, mesh


def test_large_model_is_staged_outside_bounded_record(tmp_path):
    model, _ = resource_model(large=True)
    staged = stage_model(model, directory=tmp_path)
    assert "resources" not in staged
    assert staged["urdf"] == model["urdf"]
    assert staged["resource_digest"] == hashlib.sha256(model["resources"]).hexdigest()
    assert stage_model(model, directory=tmp_path) == staged
    assert len(list((tmp_path / "models").iterdir())) == 1
    assert prepare(Record({"model": staged}, 0, 0), 8 * 1024**2)[2] < 4096


def test_archive_paths_are_never_extracted_verbatim(tmp_path):
    from xml.etree import ElementTree

    model, mesh = resource_model("../../outside.stl")
    staged = stage_model(model, directory=tmp_path)
    destination = tmp_path / "render"
    destination.mkdir()
    path, missing = materialize_model(staged, destination)
    assert missing == []
    name = ElementTree.fromstring(path.read_text()).find(".//mesh").attrib["filename"]
    assert (destination / name).resolve().is_relative_to(destination)
    assert (destination / name).read_bytes() == mesh
    assert not (tmp_path.parent / "outside.stl").exists()
    assert staged["urdf"] == model["urdf"]


def test_missing_bundle_keeps_urdf_and_reports_missing_geometry(tmp_path):
    from pathlib import Path

    model, _ = resource_model()
    staged = stage_model(model, directory=tmp_path)
    Path(staged["resource_bundle"]).unlink()
    path, missing = materialize_model(staged, tmp_path)
    assert path.is_file()
    assert "../meshes/wrist.stl" in missing


def test_primitive_model_needs_no_run_or_bundle(tmp_path):
    model = {"urdf": '<robot name="test"><link name="base"/></robot>'}
    assert stage_model(model) == model
    assert materialize_model(model, tmp_path)[1] == []


def test_changed_bundle_is_reported_instead_of_using_wrong_geometry(tmp_path):
    from pathlib import Path

    model, _ = resource_model()
    staged = stage_model(model, directory=tmp_path)
    Path(staged["resource_bundle"]).write_bytes(b"changed")
    path, missing = materialize_model(staged, tmp_path)
    assert path.is_file()
    assert "model resource digest mismatch" in missing
    assert "../meshes/wrist.stl" in missing


def test_direct_texture_resource_is_materialized(tmp_path):
    from xml.etree import ElementTree

    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("../color.png", b"texture")
    model = stage_model(
        {
            "urdf": '<robot><material><texture filename="../color.png"/></material></robot>',
            "resources": data.getvalue(),
        },
        directory=tmp_path,
    )
    path, missing = materialize_model(model, tmp_path)
    name = (
        ElementTree.fromstring(path.read_text()).find(".//texture").attrib["filename"]
    )
    assert (tmp_path / name).read_bytes() == b"texture"
    assert missing == []


@pytest.mark.parametrize("preview", [False, True])
def test_recording_contains_geometry_after_bundle_is_removed(tmp_path, preview):
    from pathlib import Path

    from rerun.chunk import RrdReader

    from lia_workbench.record import Recorder, read_records

    model, mesh = resource_model()
    staged = stage_model(model, directory=tmp_path)
    path = tmp_path / "records.rrd"
    setup = {
        "event": "experiment_setup",
        "model": staged,
        "observation": {"state": {"joint_pos": []}},
    }
    reset = {
        "event": "reset",
        "observation": {"state_time": 0.0, "state": {"joint_pos": []}},
    }
    if preview:
        import rerun as rr
        from lia_workbench.integrations.rerun import RecordMapper

        recording = rr.RecordingStream("preview-test")
        recording.save(path)
        mapper = RecordMapper(recording, preview=True)
        mapper.log(Record(setup, 0, 0))
        mapper.log(Record(reset, 1, 1))
        recording.flush(timeout_sec=3)
        recording.disconnect()
    else:
        with Recorder(path) as recorder:
            recorder.log(setup)
            recorder.log(reset)
    Path(staged["resource_bundle"]).unlink()
    if not preview:
        records = list(read_records(path))
        assert records[0].data["model"]["urdf"] == model["urdf"]
    geometry = {}
    for chunk in RrdReader(path).stream():
        for row in chunk.to_record_batch().to_pylist():
            for name, value in row.items():
                if name == "Asset3D:blob" and value:
                    geometry[chunk.entity_path] = value
    assert geometry, "RRD must contain mesh geometry, not only an external filename"
    assert all(bytes(blob[0]) == mesh for blob in geometry.values())
    assert any(entity.startswith("/epochs/0/robot/") for entity in geometry)
    assert any(entity.startswith("/epochs/1/robot/") for entity in geometry)

"""Exercise the source extension against SDK 6's removed keyword boundary."""

import ast
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest


@pytest.fixture
def patched_source(upstream, tmp_path):
    # Apply the actual deliverable patch to exact official files; the test does
    # not copy a separately maintained version of the compatibility function.
    first = subprocess.Popen(
        ["git", "-C", str(upstream), "archive", "HEAD"], stdout=subprocess.PIPE
    )
    subprocess.run(["tar", "-x", "-C", str(tmp_path)], stdin=first.stdout, check=True)
    first.stdout.close()
    assert first.wait() == 0
    destination = tmp_path / "third_party/IsaacLab"
    destination.mkdir(exist_ok=True)
    archive = subprocess.Popen(
        ["git", "-C", str(upstream / "third_party/IsaacLab"), "archive", "HEAD"],
        stdout=subprocess.PIPE,
    )
    subprocess.run(
        ["tar", "-x", "-C", str(destination)], stdin=archive.stdout, check=True
    )
    archive.stdout.close()
    assert archive.wait() == 0
    patch = (
        Path(__file__).resolve().parents[3]
        / "data/benchmarks/robodojo/isaac61-compat.patch"
    )
    subprocess.run(["git", "apply", str(patch)], cwd=tmp_path, check=True)
    return tmp_path


def test_fluid_patch_keeps_native_coefficients_and_rejects_removed_physics(
    patched_source,
):
    tmp_path = patched_source
    source = tmp_path / "env/scene_manager/objects/mdl_material.py"
    methods = [
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "add_pbd_particle_material"
    ]
    assert len(methods) == 1
    calls = []

    def sdk6(*, stage, path, friction, viscosity):
        calls.append((stage, path, friction, viscosity))
        return "native_result"

    namespace = {"particleUtils": SimpleNamespace(add_pbd_particle_material=sdk6)}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])),
            str(source),
            "exec",
        ),
        namespace,
    )
    apply = namespace["add_pbd_particle_material"]
    assert (
        apply(
            stage="stage",
            path="path",
            drag=None,
            lift=None,
            friction=0.1,
            viscosity=0.0091,
        )
        == "native_result"
    )
    assert calls == [("stage", "path", 0.1, 0.0091)]
    with pytest.raises(ValueError, match="removed"):
        apply(
            stage="stage",
            path="path",
            drag=0.1,
            lift=None,
            friction=0.1,
            viscosity=0.0091,
        )
    assert len(calls) == 1


def test_rigid_object_patch_preserves_colliders_and_rejects_articulations(
    patched_source,
):
    source = patched_source / "env/scene_manager/objects/rigid_body.py"
    namespace = {
        "Usd": SimpleNamespace(PrimRange=lambda prim: prim.descendants),
        "UsdPhysics": SimpleNamespace(
            RigidBodyAPI="body", ArticulationRootAPI="articulation", Joint="joint"
        ),
    }
    methods = [
        n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)
    ]
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])),
            str(source),
            "exec",
        ),
        namespace,
    )

    class Prim:
        def __init__(self, schemas, kind=None):
            self.schemas, self.kind = set(schemas), kind
            self.descendants = [self]

        def HasAPI(self, schema):
            return schema in self.schemas

        def IsA(self, schema):
            return self.kind == schema

        def RemoveAPI(self, schema):
            self.schemas.remove(schema)
            return True

    root, inner, mesh = (
        Prim(["body"]),
        Prim(["body", "mass"]),
        Prim(["collision", "mesh_collision"]),
    )
    # Official factory_nut has an articulation annotation on a visual child,
    # but only one body. It needs no normalization and must remain untouched.
    tagged_root, visual = Prim(["body"]), Prim(["articulation", "mass"])
    tagged_root.descendants.append(visual)
    namespace["normalize_rigid_object"](tagged_root)
    assert tagged_root.schemas == {"body"} and visual.schemas == {"mass"}
    root.descendants += [inner, mesh]
    namespace["normalize_rigid_object"](root)
    assert root.schemas == {"body"} and inner.schemas == {"mass"}
    assert mesh.schemas == {"collision", "mesh_collision"}
    # Socket has two descendant bodies, an articulation annotation, no joints.
    inner.schemas.update(["body", "articulation"])
    second = Prim(["body", "collision"])
    root.descendants.append(second)
    namespace["normalize_rigid_object"](root)
    assert inner.schemas == {"mass"} and second.schemas == {"collision"}
    root.descendants.remove(second)
    for forbidden in (Prim([], kind="joint"),):
        inner.schemas.add("body")
        root.descendants.append(forbidden)
        with pytest.raises(ValueError, match="articulated"):
            namespace["normalize_rigid_object"](root)
        assert "body" in inner.schemas  # Reject before mutating the stage.
        root.descendants.remove(forbidden)


def test_normalization_precedes_material_or_prim_view_initialization(patched_source):
    source = patched_source / "env/scene_manager/objects/rigid.py"
    tree = ast.parse(source.read_text())
    init = next(
        n
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for n in node.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    calls = [n for n in ast.walk(init) if isinstance(n, ast.Call)]
    normalize = next(
        n
        for n in calls
        if isinstance(n.func, ast.Name) and n.func.id == "normalize_rigid_object"
    )
    material = next(
        n
        for n in calls
        if isinstance(n.func, ast.Name) and n.func.id == "PhysicsMaterial"
    )
    assert normalize.lineno < material.lineno

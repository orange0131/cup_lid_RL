"""Stage model attachments during preparation; materialize geometry in the writer."""

from contextlib import ExitStack
import hashlib
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile


def stage_model(model, *, directory=None):
    model = dict(model)
    resources = model.pop("resources", b"")
    if not resources:
        return model
    if directory is None:
        from ..run import _get_run

        directory = _get_run().dir
    digest = hashlib.sha256(resources).hexdigest()
    path = Path(directory).resolve() / "models" / (digest + ".zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(resources)
        temporary.replace(path)
    return {**model, "resource_bundle": str(path), "resource_digest": digest}


def materialize_model(model, directory):
    directory = Path(directory)
    root = ElementTree.fromstring(model["urdf"])
    missing = []
    with ExitStack() as stack:
        archive = None
        if model.get("resource_bundle"):
            try:
                data = Path(model["resource_bundle"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != model["resource_digest"]:
                    raise ValueError("model resource digest mismatch")
                archive = stack.enter_context(ZipFile(BytesIO(data)))
            except (OSError, BadZipFile, ValueError) as error:
                missing.append(str(error))
        for node in root.iter():
            if node.tag not in ("mesh", "texture") or "filename" not in node.attrib:
                continue
            name = node.attrib["filename"]
            local = hashlib.sha256(name.encode()).hexdigest() + Path(name).suffix
            node.set("filename", local)
            if archive is not None:
                try:
                    path = directory / local
                    if not path.exists():
                        path.write_bytes(archive.read(name))
                    continue
                except KeyError:
                    pass
            missing.append(name)
    path = directory / "model.urdf"
    path.write_text(ElementTree.tostring(root, encoding="unicode"))
    return path, sorted(set(missing))

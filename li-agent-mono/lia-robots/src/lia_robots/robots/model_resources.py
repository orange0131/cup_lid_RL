"""Package an assembly's directly referenced URDF resources for other processes."""

from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def bundle_resources(urdf: str, directory: Path) -> bytes:
    names = sorted(
        {
            node.attrib["filename"]
            for node in ElementTree.fromstring(urdf).iter()
            if node.tag in ("mesh", "texture") and "filename" in node.attrib
        }
    )
    if not names:
        return b""
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in names:
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, (directory / name).read_bytes())
    return buffer.getvalue()

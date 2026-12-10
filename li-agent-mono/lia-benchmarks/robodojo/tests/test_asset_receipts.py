import hashlib
import json
import shutil

import pytest

from lia_robodojo.assets import verify_assets
from lia_robodojo.configuration import ASSET_REPO, ASSET_REVISION
from lia_robodojo.assets import robot_configurations


def test_native_asset_identity_rechecks_changed_layout_bytes(tmp_path, monkeypatch):
    from lia_robodojo import assets as module

    content = b"layout fixture"
    destination = tmp_path / "asset-repo"
    file = destination / "Assets/Layout/fixture.json"
    file.parent.mkdir(parents=True)
    file.write_bytes(content)
    index = {
        "repo": ASSET_REPO,
        "revision": ASSET_REVISION,
        "files": [
            {
                "path": "Assets/Layout/fixture.json",
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
                "blob_id": "",
            }
        ],
    }
    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps(index))
    monkeypatch.setattr(module, "ASSET_INDEX_SHA256", module.index_fingerprint(index))
    with pytest.raises(ValueError, match="verified"):
        module.asset_identity(destination / "Assets")
    module.verify_assets(index_path, destination)
    identity = module.asset_identity(destination / "Assets")
    assert identity["asset_revision"] == ASSET_REVISION and identity["asset_files"] == 1
    file.write_bytes(b"!" * len(content))
    with pytest.raises(ValueError, match="checksum"):
        module.asset_identity(destination / "Assets")
    # A partial verification cannot establish the full pinned inventory.
    (destination / "lia-assets-verified.json").unlink()
    file.write_bytes(content)
    index["files"].append(
        {
            "path": "Assets/Layout/missing.json",
            "size": 1,
            "sha256": "hash",
            "blob_id": "",
        }
    )
    index_path.write_text(json.dumps(index))
    monkeypatch.setattr(module, "ASSET_INDEX_SHA256", module.index_fingerprint(index))
    module.verify_assets(
        index_path, destination, patterns=["Assets/Layout/fixture.json"]
    )
    with pytest.raises(ValueError, match="verified"):
        module.asset_identity(destination / "Assets")


def test_offline_verification_rejects_same_size_tampering_and_wrong_revision(tmp_path):
    # Small synthetic files, never substitutes for official robot assets.
    content = b"synthetic asset fixture\n"
    root = tmp_path / "assets"
    path = root / "Assets/FIXTURE/config.txt"
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    index = tmp_path / "index.json"
    value = {
        "repo": ASSET_REPO,
        "revision": ASSET_REVISION,
        "files": [
            {
                "path": "Assets/FIXTURE/config.txt",
                "size": len(content),
                "sha256": None,
                "blob_id": hashlib.sha1(
                    f"blob {len(content)}\0".encode() + content
                ).hexdigest(),
            }
        ],
    }
    index.write_text(json.dumps(value))
    assert verify_assets(index, root)["files"] == 1
    path.write_bytes(b"!" * len(content))
    with pytest.raises(ValueError, match="blob checksum"):
        verify_assets(index, root)
    value["revision"] = "another_revision"
    index.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="different repository or revision"):
        verify_assets(index, root)


def test_robot_config_relocation_and_tampering_require_regeneration(tmp_path):
    source = tmp_path / "source"
    template = source / "Assets/Robots/fixture/curobo_tmp.yml"
    template.parent.mkdir(parents=True)
    template.write_text(
        "# synthetic template\nurdf_path: ${ASSETS_PATH}/Assets/Robots/fixture/robot.urdf\n"
    )
    with pytest.raises(ValueError, match="missing or stale"):
        robot_configurations(source)
    robot_configurations(source, write=True)
    relocated = tmp_path / "relocated"
    shutil.copytree(source, relocated)
    with pytest.raises(ValueError, match="missing or stale"):
        robot_configurations(relocated)
    regenerated = robot_configurations(relocated, write=True)
    assert regenerated["count"] == 1
    configured = relocated / "Assets/Robots/fixture/curobo.yml"
    configured.write_text(configured.read_text().replace("robot.urdf", "another.urdf"))
    with pytest.raises(ValueError, match="missing or stale"):
        robot_configurations(relocated)


def test_runtime_profiles_can_share_pinned_assets_without_overwriting_paths(tmp_path):
    assets = tmp_path / "asset-repo/Assets"
    template = assets / "Robots/fixture/curobo_tmp.yml"
    template.parent.mkdir(parents=True)
    template.write_text(
        "# synthetic template\nurdf_path: ${ASSETS_PATH}/Assets/Robots/fixture/robot.urdf\n"
    )
    roots = [tmp_path / "official51", tmp_path / "isaac61"]
    for root in roots:
        root.mkdir()
        (root / "Assets").symlink_to(assets, target_is_directory=True)
    first = robot_configurations(roots[0], write=True)
    second = robot_configurations(roots[1])
    assert first["files"] == second["files"]
    configured = assets / "Robots/fixture/curobo.yml"
    assert str(assets / "Robots/fixture/robot.urdf") in configured.read_text()

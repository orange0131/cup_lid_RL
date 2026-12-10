"""Prevent SDK upgrades from silently changing benchmark support or identity."""

from dataclasses import replace

import pytest

from lia_robodojo.configuration import RunConfig
from lia_robodojo.benchmark import inventory
from lia_robodojo.configuration import file_hash
from lia_robodojo.runtime import (
    check_runtime,
    check_source_profile,
    runtime_data_directory,
    runtime_support,
)
from lia_robodojo.suite import make_plan


def test_runtime_profile_rejects_incompatible_binary_stack():
    versions = {
        "isaacsim": "6.1.0.0",
        "torch": "2.11.0+cu128",
        "numpy": "2.3.1",
        "warp-lang": "1.17.0",
    }
    check_runtime("isaac61", "3.12.14", versions)
    for name, value in (
        ("isaacsim", "6.0.1.0"),
        ("torch", "2.7.0+cu128"),
        ("numpy", "1.26.0"),
    ):
        with pytest.raises(ValueError, match=name):
            check_runtime("isaac61", "3.12.14", {**versions, name: value})
    with pytest.raises(ValueError, match="Python"):
        check_runtime("isaac61", "3.11.15", versions)
    with pytest.raises(ValueError, match="runtime_profile"):
        RunConfig(runtime_profile="any-sdk")


def test_removed_cloth_is_rejected_for_both_official_garment_configs(upstream):
    tasks = inventory(upstream)["tasks"]
    rejected = {task["name"] for task in tasks if runtime_support("isaac61", task)}
    assert rejected == {"fold_clothes", "fold_clothes_random"}
    assert all(runtime_support("official51", task) is None for task in tasks)
    assert "particle cloth" in runtime_support(
        "isaac61", next(t for t in tasks if t["name"] == "fold_clothes")
    )


def test_unsupported_runtime_cannot_create_a_full_suite_plan(upstream, tmp_path):
    config = RunConfig(
        source_root=str(upstream),
        output_root=str(tmp_path),
        runtime_profile="isaac61",
        model_reference="external/policy@immutable-revision",
    )
    with pytest.raises(ValueError, match="fold_clothes"):
        make_plan(
            config, suite_id="invalid-full-suite", policy_factory="external:create"
        )
    assert not list(tmp_path.iterdir())


def test_runtime_source_profile_rejects_cross_sdk_tree_and_unreviewed_patch():
    identity = {
        "runtime_profile": "isaac61",
        "compatibility_patch_sha256": file_hash(
            runtime_data_directory() / "isaac61-compat.patch"
        ),
        "extension_sha256": file_hash(
            runtime_data_directory() / "environment-only.patch"
        ),
    }
    check_source_profile("isaac61", identity)
    with pytest.raises(ValueError, match="runtime_profile"):
        check_source_profile("official51", identity)
    with pytest.raises(ValueError, match="compatibility patch"):
        check_source_profile(
            "isaac61", {**identity, "compatibility_patch_sha256": "modified"}
        )
    with pytest.raises(ValueError, match="must not include"):
        check_source_profile(
            "official51", {**identity, "runtime_profile": "official51"}
        )


def test_source_rejects_a_stale_environment_only_seam():
    with pytest.raises(ValueError, match="environment-only"):
        check_source_profile(
            "official51", {"runtime_profile": "official51", "extension_sha256": "stale"}
        )


def test_runtime_audit_rejects_dependency_drift_and_fork_relocation(tmp_path):
    from lia_robodojo.runtime import validate_runtime_audit, expected_packages

    expected = expected_packages("isaac61")
    current = {
        name: {"version": version, "metadata_sha256": "metadata", "direct_url": None}
        for name, version in expected.items()
    }
    paths = {
        "isaaclab": "third_party/IsaacLab/source/isaaclab",
        "isaaclab-assets": "third_party/IsaacLab/source/isaaclab_assets",
        "isaaclab-tasks": "third_party/IsaacLab/source/isaaclab_tasks",
        "isaaclab-contrib": "third_party/IsaacLab/source/isaaclab_contrib",
        "nvidia-curobo": "third_party/curobo",
    }
    for name, path in paths.items():
        current[name] = {
            "version": expected.get(name, "0.2.11"),
            "metadata_sha256": "metadata",
            "direct_url": {
                "url": (tmp_path / path).as_uri(),
                "dir_info": {"editable": True},
            },
        }
    audit = {
        "runtime_profile": "isaac61",
        "python": "3.12.14",
        "distributions": current,
        "lock_sha256": "overlay",
        "pixi_lock_sha256": "sdk",
    }

    def check(value, **kw):
        return validate_runtime_audit(
            "isaac61",
            audit,
            value,
            source_root=tmp_path,
            python_version="3.12.14",
            lock_sha256=kw.get("lock", "overlay"),
            pixi_lock_sha256=kw.get("sdk", "sdk"),
        )

    check(current)
    for name in ("pillow", "h5py", "isaaclab", "websockets"):
        with pytest.raises(ValueError, match="runtime"):
            check({**current, name: {**current[name], "version": "unexpected"}})
    with pytest.raises(ValueError, match="runtime"):
        check(current, sdk="different SDK lock")
    changed = {
        **current,
        "isaaclab": {
            **current["isaaclab"],
            "direct_url": {
                "url": (tmp_path / "another-fork").as_uri(),
                "dir_info": {"editable": True},
            },
        },
    }
    # Even a regenerated receipt cannot approve another editable fork.
    audit["distributions"] = changed
    with pytest.raises(ValueError, match="fork"):
        check(changed)

"""Regressions at the benchmark and runtime interfaces, including process imports."""

import subprocess
import sys
from pathlib import Path
import hashlib
import json

import pytest


def test_one_task_description_does_not_resolve_the_whole_inventory(
    upstream, monkeypatch
):
    from lia_robodojo import configuration, benchmark

    calls = []
    original = benchmark.resolve_native

    def resolve(root, task, seed=0):
        calls.append(task)
        return original(root, task, seed)

    monkeypatch.setattr(benchmark, "resolve_native", resolve)
    # Static facts can be checked without the 41 GB asset download or Isaac.
    monkeypatch.setattr(
        benchmark,
        "source_identity",
        lambda root: {"upstream_commit": configuration.UPSTREAM_COMMIT},
    )
    monkeypatch.setattr(
        benchmark, "check_source_profile", lambda profile, identity: None
    )
    monkeypatch.setattr(
        benchmark, "asset_joint_bounds", lambda root: ([-3.0] * 14, [3.0] * 14)
    )
    facts = benchmark.describe_native(upstream, "make_kong")
    assert len(facts["robots"]) == 3 and facts["control_hz"] == 25
    assert facts["cameras"]["cam_head"] == [480, 640, 3]
    assert calls == ["make_kong"], "one task must not re-resolve all 54 configurations"


def test_worker_imports_from_an_unrelated_cwd_without_inspect(tmp_path):
    from lia_robodojo.runtime import worker_environment

    code = """
import importlib.abc, sys
class NoInspect(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith('inspect_robots'):
            raise RuntimeError('native worker must not import Inspect')
sys.meta_path.insert(0, NoInspect())
from lia_robodojo.native import NativeBackend
from lia_robodojo.worker import main
from lia_workbench.record.storage import atomic_json
print('worker import passed')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=worker_environment(),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "worker import passed" in result.stdout


def test_official_script_mode_has_source_and_split_policy_import_paths(tmp_path):
    from lia_robodojo.runtime import worker_environment

    # The upstream rollout starts an absolute main.py filename, not python -m.
    # cwd alone does not expose the repository root to script-mode imports.
    main = tmp_path / "source/src/eval_client/main.py"
    main.parent.mkdir(parents=True)
    environment = tmp_path / "source/env"
    environment.mkdir()
    (environment / "__init__.py").touch()
    (environment / "global_configs.py").write_text("ORIGIN = 'official-root'\n")
    policy = tmp_path / "source/XPolicyLab"
    policy.mkdir()
    (policy / "split_policy_fixture.py").write_text("ORIGIN = 'split-policy-root'\n")
    main.write_text(
        "from env.global_configs import ORIGIN\n"
        "assert ORIGIN == 'official-root'\n"
        "from split_policy_fixture import ORIGIN\n"
        "assert ORIGIN == 'split-policy-root'\n"
    )
    result = subprocess.run(
        [sys.executable, str(main)],
        cwd=tmp_path / "source",
        env=worker_environment(source_root=tmp_path / "source"),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_native_wheel_cannot_expose_host_site_packages_or_allocate_resources(
    tmp_path, monkeypatch
):
    import lia_workbench
    from lia_robodojo.client import WorkerClient
    from lia_robodojo.configuration import RunConfig

    # An installed wheel is below site-packages. Sharing that whole directory
    # with a native worker could override its separately audited binary stack.
    monkeypatch.setattr(
        lia_workbench,
        "__file__",
        str(tmp_path / "site-packages/lia_workbench/__init__.py"),
    )
    peer = WorkerClient(
        RunConfig(worker_python=sys.executable),
        tmp_path / "native",
        tmp_path / "worker.log",
    )
    try:
        with pytest.raises(ValueError, match="editable"):
            peer.start()
        assert peer.process is None and peer.socket is None and peer._log is None
    finally:
        peer.close()


@pytest.fixture
def source_fixture(tmp_path, monkeypatch):
    """Small synthetic Git/asset files exercise real export, patch and receipt logic."""
    from lia_robodojo import runtime, assets, configuration

    checkout = tmp_path / "checkout"
    repositories = {
        "": "src/eval_client/eval_env.py",
        "XPolicyLab": "policy.txt",
        "third_party/IsaacLab": "lab.txt",
        "third_party/curobo": "planner.txt",
    }
    pins = {}
    for name, filename in repositories.items():
        repo = checkout / name
        repo.mkdir(parents=True, exist_ok=True)
        file = repo / filename
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("VALUE = 1\n" if not name else "synthetic source fixture\n")
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "add", filename], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@localhost",
                "commit",
                "-qm",
                "synthetic source fixture",
            ],
            check=True,
        )
        pins[name] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
    monkeypatch.setattr(runtime, "UPSTREAM_COMMIT", pins.pop(""))
    monkeypatch.setattr(runtime, "SUBMODULE_PINS", pins)
    asset_root = tmp_path / "asset-repo/Assets"
    file = asset_root / "Layout/fixture.json"
    file.parent.mkdir(parents=True)
    content = b'{"synthetic":true}\n'
    file.write_bytes(content)
    index = {
        "repo": configuration.ASSET_REPO,
        "revision": configuration.ASSET_REVISION,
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
    monkeypatch.setattr(assets, "ASSET_INDEX_SHA256", assets.index_fingerprint(index))
    assets.verify_assets(index_path, asset_root.parent)
    patch = tmp_path / "fixture.patch"
    patch.write_text(
        "diff --git a/src/eval_client/eval_env.py b/src/eval_client/eval_env.py\n"
        "--- a/src/eval_client/eval_env.py\n+++ b/src/eval_client/eval_env.py\n"
        "@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"
    )
    return checkout, asset_root, patch, tmp_path / "prepared"


def test_prepared_source_export_verifies_patch_forks_and_asset_drift(source_fixture):
    from lia_robodojo.runtime import prepare_source, source_identity

    checkout, assets, patch, destination = source_fixture
    identity = prepare_source(checkout, destination, patch, assets)
    assert source_identity(destination) == identity
    assert (destination / "src/eval_client/eval_env.py").read_text() == "VALUE = 2\n"
    assert (destination / "Assets").is_symlink()
    fork = destination / "XPolicyLab/policy.txt"
    original = fork.read_bytes()
    fork.write_text("source modified after preparation\n")
    with pytest.raises(ValueError, match="source changed"):
        source_identity(destination)
    fork.write_bytes(original)
    layout = assets / "Layout/fixture.json"
    layout.write_bytes(b"!" * layout.stat().st_size)
    with pytest.raises(ValueError, match="checksum"):
        source_identity(destination)


@pytest.mark.parametrize("failure", ["wrong_pin", "dirty_file"])
def test_preparation_refuses_dirty_or_wrong_pin_before_creating_a_tree(
    source_fixture, monkeypatch, failure
):
    from lia_robodojo import runtime

    checkout, assets, patch, destination = source_fixture
    if failure == "wrong_pin":
        monkeypatch.setattr(
            runtime,
            "SUBMODULE_PINS",
            {**runtime.SUBMODULE_PINS, "XPolicyLab": "wrong-pin"},
        )
        expected = ValueError
    else:
        (checkout / "src/eval_client/eval_env.py").write_text("VALUE = dirty\n")
        expected = subprocess.CalledProcessError
    with pytest.raises(expected):
        runtime.prepare_source(checkout, destination, patch, assets)
    assert not destination.exists()


def test_failed_preparation_is_rejected_by_the_source_interface(source_fixture):
    from lia_robodojo.runtime import prepare_source, source_identity

    checkout, assets, patch, destination = source_fixture
    patch.write_text(patch.read_text().replace("VALUE = 1", "VALUE = nonexistent"))
    with pytest.raises(subprocess.CalledProcessError):
        prepare_source(checkout, destination, patch, assets)
    assert (destination / "PREPARATION_FAILED").is_file()
    with pytest.raises(ValueError, match="preparation failed"):
        source_identity(destination)


def test_embodiment_finishes_a_cutoff_worker_and_returns_an_idempotent_receipt(
    tmp_path,
):
    from lia_robodojo.configuration import RunConfig
    from lia_robodojo.embodiment import RoboDojoEmbodiment
    from lia_robodojo.task import make_task

    config = RunConfig(
        synthetic=True,
        worker_python=sys.executable,
        output_root=str(tmp_path),
        run_id="cutoff",
    )
    body = RoboDojoEmbodiment(config, worker_log=tmp_path / "owned-worker.log")
    body.reset(make_task(config).scenes[0])
    receipt = body.finish()
    assert receipt == body.finish() and receipt["exit_code"] == 0
    assert Path(receipt["log"]).is_file()
    assert not (body.run_dir / "native/_result.json").exists(), (
        "cutoff must not become a scored episode"
    )


def test_run_preserves_primary_failure_and_records_cleanup_failure(
    tmp_path, monkeypatch
):
    from lia_robodojo import runner
    from lia_robodojo.configuration import RunConfig

    original = runner.RoboDojoEmbodiment

    class CleanupFailure(original):
        def finish(self):
            super().finish()
            raise RuntimeError("diagnostic cleanup failure")

    monkeypatch.setattr(runner, "RoboDojoEmbodiment", CleanupFailure)
    config = RunConfig(
        synthetic=True,
        worker_python=sys.executable,
        output_root=str(tmp_path),
        run_id="failure",
    )
    with pytest.raises(ModuleNotFoundError):
        runner.run(config, policy_factory="missing_external_policy:create")
    manifest = json.loads((tmp_path / "failure/manifest.json").read_text())
    assert manifest["status"] == "failed" and "ModuleNotFoundError" in manifest["error"]
    assert "diagnostic cleanup failure" in manifest["cleanup_error"]


def test_persisted_suite_plan_uses_actual_protocol_and_rejects_tampering(
    upstream, tmp_path, monkeypatch
):
    from lia_robodojo import suite
    from lia_robodojo.configuration import RunConfig

    # Asset-free plan checks; native layout ordering/coverage are tested separately.
    monkeypatch.setattr(
        suite, "layouts", lambda *args: [{"layout_id": i} for i in range(50)]
    )
    config = RunConfig(
        source_root=str(upstream),
        output_root=str(tmp_path),
        model_reference="external/policy@fixed-revision",
    )
    path = suite.make_plan(
        config, suite_id="saved-plan", policy_factory="external:create", chunk_size=4
    )
    plan = json.loads(path.read_text())
    assert len(plan["jobs"]) == 162 and plan["protocol"]["episodes"] == 6300
    assert sum(len(j["config"]["layout_ids"]) for j in plan["jobs"]) == 6300
    with pytest.raises(FileNotFoundError):
        suite.summarize_plan(path)
    plan["model_reference"] = "another/model"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="plan was changed"):
        suite.run_plan(path)

"""No hardware, GPU or real model launch required."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from dual import lid_policy as lid
from dual.setup import sha
from deploy.fr3_sharpa_control import controller
from deploy.fr3_sharpa_control.plan import plan_environment


def snapshot(folder, version, **changes):
    manifest = dict(
        identity=lid.IDENTITY,
        reward_version=lid.REWARD_VERSION,
        version=version,
        vla_step=10,
        settings=dict(
            action_dim=58,
            replan_steps=lid.WINDOW,
            critic_camera_keys=lid.CAMERAS,
            edit_scale=0.02,
            edit_action_xyzg=False,
            N=8,
            n_edit_samples=8,
        ),
    )
    manifest.update(changes)
    path = folder / f"expo-{version}.safetensors"
    tensors = {f"{k}/x": np.zeros(1) for k in ("vla", "critic", "editor", "encoder")}
    save_file(tensors, path, metadata={"manifest": json.dumps(manifest)})
    return path


@pytest.fixture
def policies(tmp_path, monkeypatch):
    monkeypatch.setattr(lid, "POLICIES", tmp_path)
    source = snapshot(tmp_path, 50)
    digest = sha(source)
    source.rename(tmp_path / f"{digest}.safetensors")
    return digest


def test_catalog_is_live_and_filtered(policies, tmp_path):
    assert [p["version"] for p in lid.catalog()] == [None, 50]
    newer = snapshot(tmp_path, 100)
    snapshot(tmp_path, 60, reward_version="old")
    snapshot(tmp_path, 70, identity="another model")
    snapshot(tmp_path, 80).rename(tmp_path / "expo-90.safetensors")
    (tmp_path / "expo-120.safetensors").write_bytes(b"partial")
    (tmp_path / ("c" * 64 + ".safetensors")).symlink_to(newer)
    (tmp_path / "partial.download").write_bytes(b"partial")
    assert [p["version"] for p in lid.catalog()] == [None, 100, 50]
    assert lid.resolve(sha(newer))[1] == newer
    assert lid.resolve(policies)[0]["version"] == 50
    for bad in ["../expo-100.safetensors", "b" * 64, None]:
        with pytest.raises(ValueError):
            lid.resolve(bad)
    lid.resolve(policies)[1].unlink()
    with pytest.raises(ValueError):
        lid.resolve(policies)


def test_lid_choice_bound_to_plan_and_approval(policies, monkeypatch):
    monkeypatch.setenv("DUAL_POLICY", "other")
    monkeypatch.setenv("DUAL_WEIGHTS", "old")
    ui = controller.DeploymentController(Path.cwd())
    settings = json.loads(Path(".deployment/control_last.json").read_text())
    base = ui.preview(dict(settings, lid_policy="base"))
    expo = ui.preview(dict(settings, lid_policy=policies))
    assert base["model"] == expo["model"]
    for field in ("hardware", "execute", "check", "home_sha256"):
        assert base[field] == expo[field]
    assert base["model_key"] != expo["model_key"]
    assert base["approval"] != expo["approval"]
    env = plan_environment(base)
    assert env["DUAL_POLICY"] == "base" and "DUAL_WEIGHTS" not in env
    env = plan_environment(expo)
    assert env["DUAL_POLICY"] == policies and env["DUAL_WEIGHTS"] == str(
        lid.resolve(policies)[1]
    )
    ui.model_key = base["model_key"]
    ui.model_ready = True
    with pytest.raises(ValueError):
        ui._require_model(expo, env)
    with pytest.raises(ValueError):
        ui.start(expo["settings"], expected_approval=base["approval"])


def test_status_only_after_handshake(policies, monkeypatch, tmp_path):
    ui = controller.DeploymentController(Path.cwd())
    ui.directory = tmp_path
    settings = json.loads(Path(".deployment/control_last.json").read_text())
    ui.plan = ui.preview(dict(settings, lid_policy=policies))
    env = plan_environment(ui.plan)
    assert ui.snapshot()["loaded_lid"] is None
    reply = {"dual_policy": policies, "expo_version": 50}
    monkeypatch.setattr(
        controller.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout=json.dumps(reply), returncode=0),
    )
    assert ui._probe(env)
    assert ui.snapshot()["loaded_lid"] is None
    ui.model_ready = True
    ui.model_key = ui.plan["model_key"]
    assert ui.snapshot()["loaded_lid"]["version"] == 50
    reply["expo_version"] = 51
    with pytest.raises(RuntimeError):
        ui._require_model(ui.plan, env)
    assert ui.snapshot()["loaded_lid"] is None
    reply.update(expo_version=50, dual_policy="b" * 64)
    assert not ui._probe(env)
    assert lid.confirmed({"dual_policy": "base"}, lid.BASE) == lid.BASE
    ui._close_model()
    assert ui.loaded_lid is None

"""Distinguish renderer variation from an altered image in the bridge."""

from dataclasses import replace
import sys

import numpy as np
import pytest
from inspect_robots.errors import EmbodimentFault
from lia_robodojo.configuration import RunConfig
from lia_robodojo.embodiment import RoboDojoEmbodiment
from lia_robodojo.task import make_task


def test_altered_rpc_rgb_is_rejected_before_it_reaches_the_policy(tmp_path):
    config = RunConfig(
        synthetic=True,
        worker_python=sys.executable,
        output_root=str(tmp_path),
        timeout_s=5,
    )
    body = RoboDojoEmbodiment(config, run_dir=tmp_path / "run")
    original = body.client.call

    def corrupt(op, **kwargs):
        result = original(op, **kwargs)
        if op == "reset":
            result["observation"]["images"]["cam_head"][0, 0, 0] ^= np.uint8(1)
        return result

    body.client.call = corrupt
    try:
        with pytest.raises(EmbodimentFault, match="image.*integrity"):
            body.reset(make_task(config).scenes[0])
    finally:
        body.close()
    assert body.client.process.returncode == 0


def test_worker_source_drift_is_rejected_before_reset_or_policy(tmp_path):
    config = RunConfig(
        synthetic=True,
        worker_python=sys.executable,
        output_root=str(tmp_path),
        timeout_s=5,
    )
    body = RoboDojoEmbodiment(config, run_dir=tmp_path / "run")
    original = body.client.call
    called = []

    def changed_source(op, **kwargs):
        called.append(op)
        result = original(op, **kwargs)
        if op == "describe":
            result["identity"] = {
                **result["identity"],
                "asset_index_sha256": "different-assets",
            }
        return result

    body.client.call = changed_source
    try:
        with pytest.raises(EmbodimentFault, match="description differs"):
            body.reset(make_task(config).scenes[0])
    finally:
        body.close()
    assert "reset" not in called
    assert body.client.process.returncode == 0

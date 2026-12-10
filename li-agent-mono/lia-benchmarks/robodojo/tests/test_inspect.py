import sys
import json

import numpy as np
import pytest
from inspect_robots import Action, ActionSemantics, Box
from inspect_robots.approver import DeltaLimitApprover
from inspect_robots.conformance import assert_embodiment_conformant
from inspect_robots.errors import SafetyAbort

from lia_robodojo.artifacts import validate_run
from lia_robodojo.configuration import RunConfig
from lia_robodojo.embodiment import NativeBoundsApprover, RoboDojoEmbodiment
from lia_workbench.record.trials import read_record
from lia_robodojo.scoring import NativePartialScore


def test_inspect_conformance_without_starting_worker(tmp_path):
    body = RoboDojoEmbodiment(
        RunConfig(synthetic=True, worker_python=sys.executable), run_dir=tmp_path
    )
    assert_embodiment_conformant(body.info)
    assert body.client.process is None
    assert body.info.action_space.semantics.control_mode == "joint_pos"
    assert body.info.control_hz == 25
    assert "seedable" not in body.info.capabilities
    body.close()


def test_installed_inspect_plugin_factories_work_without_workbench(tmp_path):
    from inspect_robots.registry import resolve

    configuration = tmp_path / "fixture.json"
    configuration.write_text(
        json.dumps({"synthetic": True, "worker_python": sys.executable})
    )
    body = resolve("embodiment", "robodojo", config=str(configuration))
    task = resolve("task", "robodojo", config=str(configuration))
    scorer = resolve("scorer", "robodojo_partial_score")
    assert body.client.process is None and task.max_steps == 3
    assert scorer.name == "robodojo_partial_score"
    body.close()


def test_real_inspect_eval_and_saved_record_rescoring(synthetic_run):
    result = validate_run(synthetic_run)
    assert result["synthetic"] is True
    assert result["score"] == 0.375 and result["success_rate"] == 0
    assert [e["layout_id"] for e in result["episodes"]] == [2, 7]
    assert all(e["policy_actions"] == 3 for e in result["episodes"])
    for path in (synthetic_run / "records").glob("*.json"):
        record = read_record(path)
        assert NativePartialScore()(record, None).value == 0.375
        assert record.seed not in (2, 7)
        assert record.steps[0].image_refs["cam_head"].load().shape == (480, 640, 3)


def test_approver_preserves_native_actions_and_rejects_without_clipping(tmp_path):
    body = RoboDojoEmbodiment(RunConfig(synthetic=True), run_dir=tmp_path)
    approver = NativeBoundsApprover(body.info.action_space)
    action = Action(np.zeros(14))
    assert approver.review(action, {}) is action
    with pytest.raises(SafetyAbort, match="outside native"):
        approver.review(Action(np.ones(14) * 4), {})
    body.close()


def test_ee_mode_is_explicitly_rejected_and_default_delta_approver_cannot_limit_absolute_quaternions():
    with pytest.raises(ValueError, match="absolute wxyz"):
        RunConfig(action_mode="ee")
    quaternion_space = Box(
        (16,),
        np.ones(16) * -1,
        np.ones(16),
        ActionSemantics(
            "eef_abs_pose", rotation_repr="quat_wxyz", gripper="continuous"
        ),
    )
    with pytest.raises(ValueError, match="absolute rotation_repr"):
        DeltaLimitApprover(quaternion_space)


def test_short_or_errored_record_cannot_be_mislabeled_a_benchmark_score(synthetic_run):
    record = read_record(next((synthetic_run / "records").glob("*.json")))
    record.steps.pop()
    with pytest.raises(ValueError, match="native termination"):
        NativePartialScore()(record, None)
    record.status = "error"
    with pytest.raises(ValueError, match="errored"):
        NativePartialScore()(record, None)

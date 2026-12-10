import json
import shutil

import pytest

from lia_robodojo.artifacts import normalize_native, validate_exclusions, validate_run


@pytest.fixture
def copied_run(synthetic_run, tmp_path):
    target = tmp_path / "run"
    shutil.copytree(synthetic_run, target)
    return target


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda r: r.update(eval_time=99), "count"),
        (lambda r: r["details"]["1"].update(layout_id=2), "duplicated"),
        (lambda r: r["details"]["0"].update(score=37.5), "0..1"),
        (lambda r: r.update(score=0.375), "units"),
        (lambda r: r.update(success_rate=1), "disagrees"),
        (lambda r: r["details"].pop("1"), "count"),
        (lambda r: r["details"]["0"].update(success="false"), "types"),
    ],
)
def test_native_results_reject_missing_duplicate_or_mis_scaled_episodes(
    copied_run, mutation, match
):
    path = copied_run / "native/_result.json"
    value = json.loads(path.read_text())
    mutation(value)
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match=match):
        validate_run(copied_run)


@pytest.mark.parametrize(
    "field,value",
    [
        ("run_id", "other"),
        ("model_reference", "other/model-version"),
        ("benchmark_seed", 2),
        ("source", {"synthetic": False}),
    ],
)
def test_native_and_inspect_artifacts_cannot_mix_runs_models_or_versions(
    copied_run, field, value
):
    path = copied_run / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="different|versions"):
        validate_run(copied_run)


def test_exit_zero_is_not_sufficient_when_media_or_metadata_is_missing(copied_run):
    next((copied_run / "native").glob("*.mp4")).unlink()
    with pytest.raises(ValueError, match="missing native camera"):
        validate_run(copied_run)


def test_moved_run_reanchors_frames_and_missing_inspect_media_is_rejected(copied_run):
    assert validate_run(copied_run)["score"] == 0.375
    next((copied_run / "inspect").rglob("*.npy")).unlink()
    with pytest.raises(ValueError, match="media sidecar"):
        validate_run(copied_run)


def test_nonzero_exit_is_not_accepted_even_with_complete_files(copied_run):
    path = copied_run / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["worker_exit_code"] = 7
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="clean worker exit"):
        validate_run(copied_run)


def test_duplicate_json_keys_are_not_silently_overwritten(copied_run):
    (copied_run / "native/_result.json").write_text('{"eval_time": 2, "eval_time": 1}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        validate_run(copied_run)


def test_excluded_layouts_are_accounted_and_replaced_without_policy_failure_scores():
    validate_exclusions(
        [0, 1], [1, 2], [{"layout_id": 0, "reason": "unstable_layout"}], [2]
    )
    with pytest.raises(ValueError, match="replaced"):
        validate_exclusions(
            [0, 1], [1], [{"layout_id": 0, "reason": "unstable_layout"}], []
        )
    with pytest.raises(ValueError, match="instability"):
        validate_exclusions(
            [0], [1], [{"layout_id": 0, "reason": "policy_failure"}], [1]
        )
    validate_exclusions(
        [0],
        [2],
        [
            {"layout_id": 0, "reason": "unstable_layout"},
            {"layout_id": 1, "reason": "physx_broken_layout"},
        ],
        [1, 2],
    )

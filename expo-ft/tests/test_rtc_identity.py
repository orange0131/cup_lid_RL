import json
from pathlib import Path

import pytest

from single_franka.rtc_model import identity


@pytest.fixture
def checkpoint(tmp_path):
    manifest = json.loads(
        (
            Path(__file__).parents[1]
            / "single_franka/checkpoint_runtime/source_manifest.json"
        ).read_text()
    )
    runtime = dict(source_lock={}, task_lock={})
    for name, entry in manifest["files"].items():
        lock = "task_lock" if name == "action_supervision.py" else "source_lock"
        runtime[lock][entry["training_path"]] = entry["source_sha256"]
    document = dict(
        artifact_name="checkpoint 12000",
        run_metadata={
            "pi05-plan.json": dict(
                module="company_tasks.pi05.cup_grasping.baseline.cup_single_franka_fullft_v1",
                training_mode="fullft",
                runtime=runtime,
                values=dict(
                    action_semantics="delta",
                    rtc_max_delay=10,
                    action_horizon=50,
                    asset_id="new-norm",
                ),
            )
        },
    )
    return tmp_path, document


def save(checkpoint):
    root, document = checkpoint
    (root / "deployment_identity.json").write_text(json.dumps(document))
    return root


@pytest.mark.parametrize("step", [5999, 12000])
def test_compatible_rtc_checkpoint_is_selected_by_contract_not_step(checkpoint, step):
    checkpoint[1]["artifact_name"] = f"checkpoint {step}"
    assert identity(save(checkpoint))["asset_id"] == "new-norm"


@pytest.mark.parametrize(
    "field,value",
    [
        ("action_semantics", "absolute"),
        ("rtc_max_delay", 0),
        ("action_horizon", 16),
    ],
)
def test_incompatible_action_contract_is_rejected(checkpoint, field, value):
    checkpoint[1]["run_metadata"]["pi05-plan.json"]["values"][field] = value
    with pytest.raises(ValueError, match="compatible"):
        identity(save(checkpoint))


@pytest.mark.parametrize(
    "lock,path",
    [
        ("source_lock", "src/openpi/models/pi0.py"),
        ("task_lock", "company_tasks/pi05/action_supervision.py"),
    ],
)
def test_same_shapes_cannot_bypass_training_runtime_identity(checkpoint, lock, path):
    checkpoint[1]["run_metadata"]["pi05-plan.json"]["runtime"][lock][path] = "different"
    with pytest.raises(ValueError, match="differs from pinned RTC"):
        identity(save(checkpoint))

import json
import sys

from lia_robodojo.artifacts import validate_run
from lia_robodojo.configuration import RunConfig
from lia_workbench.record.trials import read_record
from lia_robodojo.runner import run


def test_native_exclusions_restart_real_worker_and_preserve_completed_results(
    tmp_path, monkeypatch
):
    # The fixture fails in the child process, after an earlier episode completed.
    monkeypatch.setenv("LIA_ROBODOJO_SYNTHETIC_EXCLUSIONS", "[1, 2]")
    directory = run(
        RunConfig(
            synthetic=True,
            worker_python=sys.executable,
            output_root=str(tmp_path),
            run_id="recovery",
            layout_ids=(0, 1),
        )
    )
    result = validate_run(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert [e["layout_id"] for e in result["episodes"]] == [0, 3]
    assert [e["layout_id"] for e in manifest["exclusions"]] == [1, 2]
    assert manifest["replacements"] == [2, 3]
    assert len(manifest["workers"]) == 3 and manifest["workers"][-1]["exit_code"] == 0
    failed = [read_record(p) for p in (directory / "failed-trials").glob("*.json")]
    assert len(failed) == 2 and all(r.status == "error" for r in failed)
